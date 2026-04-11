import warnings
from mmcv.cnn import ConvModule

import torch
from torch import nn, Tensor
from mmdet.registry import MODELS

from mmengine.model import BaseModule
from mmcv.cnn.bricks.transformer import MultiheadAttention


@MODELS.register_module()
class OcclusionDynamicQueryFuser(BaseModule):

    def __init__(
        self,
        num_cluster: int = 64,
        query_dims: int = 256,
        code_dims: int = 512,
        codebook: str = None
    ):
        super().__init__()
        if codebook is None:
            warnings.warn(f"当前的动态query增强是随机初始化的，请添加codebook作为输入")
            self.codebook = torch.randn(num_cluster, code_dims)
            
        else:
            self.codebook = torch.load(codebook)
        self.codebook = torch.nn.Parameter(self.codebook)
        self.codebook.requires_grad = False
        self.code_dims = code_dims
        self.num_cluster = num_cluster
        self.query_dims = query_dims
        # self.attn = MultiheadAttention()
        # self.norm = nn.LayerNorm(self.embed_dims)
        self.mlp = nn.Sequential(
                                 nn.Linear(query_dims, code_dims), 
                                 nn.ReLU())

        self.down_mlp = nn.Sequential(nn.Linear(code_dims, query_dims), 
                                      nn.ReLU())
       

        self.plus_weight = nn.Sequential(nn.Linear(code_dims, 1), 
                                      nn.ReLU())
        nn.init.xavier_uniform_(self.plus_weight[0].weight)

    def forward(
        self,
        query: Tensor,
    ):
        """
        Args:
            query (Tensor): content query, [BS,num_query, query_dim]
        Returns:
            query (Tensor): augmented query after interacte with codebook, has shape [BS,num_query, query_dim], same as input query.
        """
        query = self.mlp(query)
        # query = self.attn(query, self.codebook,self.codebook)
        # query = self.norm(query)
        l2_dist = torch.cdist(query, self.codebook, p=2)
        argmin_ids = l2_dist.argmin(2)
        most_similarity_prior = self.codebook[argmin_ids]
        weights = self.plus_weight(query)
        augmented_query = query + weights * most_similarity_prior
        return self.down_mlp(augmented_query)



# if __name__ == "__main__":
#     query = torch.randn(2, 500, 256)
#     fuser = OcclusionDynamicQueryFuser()
#     query = fuser(query)
#     print(query.shape)
