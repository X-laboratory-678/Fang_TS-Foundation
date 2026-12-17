# Third-Party Notices and Model Weight Licenses

The original source code in this repository is licensed under the Apache License 2.0 (`LICENSE`). External pretrained models, baseline implementations, and public benchmark datasets referenced or evaluated in the study remain subject to their respective licenses and terms of use:

1. **Meta Llama 3 (`meta-llama/Meta-Llama-3-8B-Instruct`)**
   - Governed by the Meta Llama 3 Community License Agreement.
   - No Meta Llama 3 base weights are redistributed in this repository or in external adapter archives. Users must obtain the base model directly from Meta or Hugging Face.

2. **Dedicated Time-Series Foundation Model Baselines**
   - `amazon/chronos-2` (commit `29ec3766`): Apache License 2.0.
   - `Salesforce/moirai-2.0-R-small` (commit `30f43ff0`): Apache License 2.0.
   - `google/timesfm-2.5-200m-transformers` (commit `5a9806b9`): Apache License 2.0.

3. **Benchmark Datasets**
   - UCI Machine Learning Repository datasets: ElectricityLoadDiagrams20112014 (`10.24432/C58C86`), Beijing Multi-Site Air Quality (`10.24432/C5RK5G`), MetroPT-3 (`10.24432/C5VW3R`), Bike Sharing (`10.24432/C5W894`), Online Retail II (`10.24432/C5CG6D`).
   - European Central Bank Euro Foreign Exchange Reference Rates (`ecb.europa.eu`).
   - Salesforce GIFT-Eval (`Salesforce/GiftEval`, revision `30841734`): Apache License 2.0 (underlying constituent series retain their original source licenses).
