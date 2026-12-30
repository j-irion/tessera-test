# Full-year test comparison, including ConvNeXt-XL

`results.json` pools seasonal pixel counts and squared errors before taking the square root; it does not average seasonal RMSEs. All 17 rows use the same 30,072 available test images from 2,773 chips. Images from the same chip share their reference map. Training periods and image counts are reported separately.

This snapshot adds the completed ConvNeXt-XL annual teacher to the 16 models in `results/biomassters_year_all_models_01/`, which remains unchanged. The source evaluation is `results/biomassters_year_cnn_siena_01/convnext_xl.json`, copied from `siena09` and SHA-256 verified. Its overall pooled RMSE is checked against the saved full-year evaluation, and seasonal counts and errors are checked against the common test observations.

ResNet-50 and ConvNeXt-XL use RGB inputs, whereas the other teachers use multispectral bands. The matched-budget students use 20,433 training images and spring validation; seasonal rows describe training data, not separate test seasons. KD students use the annual TerraMind teacher.
