Parsed from provenance.transform in features/<encoder>/config.json (source 'features') or, when that archive was not restored, benchmarks/<encoder>/batch_plan.json (source 'benchmark'); both come from the same create() call in RQ3. Check transforms_raw.json by eye. features and benchmark records agree for: Virchow2 (yes).

| Encoder | Resize (cạnh ngắn) | Center crop | Phần cạnh patch được nhìn | Phần diện tích | Nguồn |
|---|---|---|---|---|---|
| ResNet-50 | 232 | 224 | 96,6% | 93,2% | benchmark |
| EfficientNetV2-S | 384 | 384 | 100,0% | 100,0% | benchmark |
| Swin-T | 232 | 224 | 96,6% | 93,2% | benchmark |
| ConvNeXt-V2 Base | 256 | không | 100,0% | 100,0% | benchmark |
| UNI | 224 | không | 100,0% | 100,0% | benchmark |
| Virchow2 | 224 | không | 100,0% | 100,0% | features |
| Phikon-v2 | 224 | 224 | 100,0% | 100,0% | benchmark |
