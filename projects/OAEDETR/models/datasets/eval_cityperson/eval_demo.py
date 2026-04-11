from .coco import COCO
from .eval_MR_multisetup import COCOeval
import sys
# sys.path.append('/home/syang/workspaces/mmdet/projects/CINO/models/datasets/eval_cityperson')


def validate(annFile, dt_path):
    mean_MR = []
    my_id_setup = []
    for id_setup in range(0, 5):
        cocoGt = COCO(annFile)
        cocoDt = cocoGt.loadRes(dt_path)
        imgIds = sorted(cocoGt.getImgIds())
        cocoEval = COCOeval(cocoGt, cocoDt, 'bbox')
        cocoEval.params.imgIds = imgIds
        cocoEval.evaluate(id_setup)
        cocoEval.accumulate()
        mean_MR.append(cocoEval.summarize2())
        my_id_setup.append(id_setup)
    return mean_MR



if __name__  == '__main__':
    from coco import COCO
    from eval_MR_multisetup import COCOeval
    annType = 'bbox'      #specify type here
    print('Running demo for *%s* results.'%(annType))

    #initialize COCO ground truth api
    annFile = '/home/syang/workspaces/datasets/CityPerson/annotations/val_gt.json'
    # initialize COCO detections api
    resFile = '/home/syang/workspaces/mmdet/weights/results.bbox.json'

    ## running evaluation
    # res_file = open("results.txt", "w")
    cocoGt = COCO(annFile)
    cocoDt = cocoGt.loadRes(resFile)
    imgIds = sorted(cocoGt.getImgIds())
    cocoEval = COCOeval(cocoGt,cocoDt,annType)
    cocoEval.params.imgIds  = imgIds
    mean_MR = []
    my_id_setup = []
    for id_setup in range(0,4):
        cocoEval.evaluate(id_setup)
        cocoEval.accumulate()
        mean_MR.append(cocoEval.summarize2())
        my_id_setup.append(id_setup)
    
    print(mean_MR, my_id_setup)
    # res_file.close()