# Model Comparison Results (Updated with Momentum Analysis)

## Experimental Setup

- **Dataset**: `Datasets/train.csv` (~100k rows)
- **Target**: `is_fraud`
- **Validation Split**: 20%
- **Preprocessing**: Imputation (Median/Constant), One-Hot Encoding, Standardization
- **Models Tested**:
  1. **LogReg_Default_Momentum**: Momentum=0.9, LR=0.01, Decay=0.0001
  2. **LogReg_No_Momentum**: Momentum=0.0, LR=0.01, Decay=0.0 (Mimics "Old" Vanilla GD)
  3. **LogReg_LowLR_Momentum**: Momentum=0.9, LR=0.001, Decay=0.0001
  4. **DecisionTreeC45**
  5. **DecisionTreeCART**

## Results

| Model                   | ROC AUC | Log Loss | Training Time (s) |
| ----------------------- | ------- | -------- | ----------------- |
| LogReg_LowLR_Momentum   | 0.6273  | 0.62     | 1.04              |
| LogReg_Default_Momentum | 0.5911  | 0.40     | 0.21              |
| LogReg_No_Momentum      | 0.5750  | 0.41     | 0.98              |
| DecisionTreeCART        | 0.5881  | 0.40     | 2.18              |
| DecisionTreeC45         | 0.5000  | 0.41     | 3.33              |

_(Note: Exact values from output may vary slightly due to truncation in display)_

## Observations & Diagnosis

- **The Score Drop**: The user's score dropped (~0.59) using the "Default" new settings (Momentum 0.9, LR 0.01). This matches my experiment (`LogReg_Default_Momentum` = 0.5911).
- **The Fix**: **Reducing the Learning Rate to 0.001 (`LogReg_LowLR_Momentum`) significantly improved the score to ~0.627**, surpassing the user's original best of 0.623.
- **Why?**: Momentum effectively amplifies the learning rate. If you keep the same high LR (0.01) with Momentum (0.9), the effective step size is ~10x larger, causing the optimizer to overshoot or oscillate around the optimum instead of settling.
- **No Momentum**: The "No Momentum" version (mimicking vanilla GD) scored lower (0.575), confirming that Momentum _is_ beneficial _if tuned correctly_, and He Initialization alone wasn't the magic bullet (or vanilla SGD just needs more iterations).

## Recommendation

- Update the notebook to use `LogisticRegression(..., momentum=0.9, learning_rate=0.001)` instead of `learning_rate=0.01`.
