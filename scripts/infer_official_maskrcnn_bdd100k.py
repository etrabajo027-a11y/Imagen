#!/usr/bin/env python3
"""Run inference with the official SysCV BDD100K Mask R-CNN checkpoint (MMDetection 2.x)."""
import argparse
import json
from pathlib import Path
import torch
from mmdet.apis import init_detector, inference_detector

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--images",required=True,nargs="+")
    p.add_argument("--out",default="official-maskrcnn-inference")
    p.add_argument("--device",default="cpu")
    args=p.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    model=init_detector(args.config,args.checkpoint,device=args.device)
    rows=[]
    for image_path in args.images:
        result=inference_detector(model,image_path)
        bbox_result,segm_result=result if isinstance(result,tuple) else (result,None)
        detections=[]
        for class_id,class_boxes in enumerate(bbox_result):
            for box in class_boxes:
                if len(box)>=5:
                    detections.append({"class_id":class_id+1,"score":float(box[4]),
                      "bbox_xyxy":[float(x) for x in box[:4]]})
        masks=0
        if segm_result is not None:
            masks=sum(len(x) for x in segm_result)
        rows.append({"image":str(image_path),"detections":len(detections),
          "instance_masks":masks,"top_detections":sorted(detections,key=lambda x:x["score"],reverse=True)[:20]})
        model.show_result(image_path,result,out_file=str(out/(Path(image_path).stem+"_prediction.jpg")),
          score_thr=0.3,show=False)
    report={"status":"PASS","model":"official SysCV BDD100K Mask R-CNN R50-FPN 3x",
      "framework":"MMDetection 2.x","device":args.device,"images":rows}
    (out/"inference_report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
