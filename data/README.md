# data/

Empty on purpose. The datasets (~35 GB raw) are downloaded **on CCR** into
`$PROJ/data` by `data_prep/download.sh`; nothing here is committed. The folders mirror that
layout so paths in configs read the same locally and on CCR.

```
data/
  coco_stuff164k/
    images/{train2017,val2017}/*.jpg
    annotations/{train2017,val2017}/*_labelTrainIds.png      (COCO-Stuff, 171 classes)
    annotations/val2017/*_instanceTrainIds.png               (COCO-Object, 81 classes)
  VOCdevkit/
    VOC2012/{JPEGImages,SegmentationClass,ImageSets/Segmentation}          (VOC-20/21)
    VOC2010/{JPEGImages,SegmentationClassContext,ImageSets/SegmentationContext}  (Context-59/60)
  ade/ADEChallengeData2016/{images,annotations}/{training,validation}
  cityscapes/{leftImg8bit,gtFine}/{train,val,test}/<city>/
  _raw/      downloaded archives (delete after checks pass)
  _packed/   .tar files that jobs extract to node-local scratch
```

| Benchmark | Val images | Classes |
|---|---|---|
| VOC-21 / VOC-20 | 1,449 | 21 / 20 |
| Context-60 / Context-59 | 5,105 | 60 / 59 |
| COCO-Stuff | 5,000 | 171 |
| COCO-Object | 5,000 | 81 |
| ADE20K | 2,000 | 150 |
| Cityscapes | 500 | 19 |

For local debugging, copy a handful of val images per dataset from CCR into the same layout.
