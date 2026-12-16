// Baseline regressors of the paper, shown in the leaderboard of the Results section together with the
// Kaggle leaderboard (src/leaderboard.js). rmse: test RMSE of the paper (results_compare_models/test_metrics.csv),
// mean over five seeds for the neural networks; the classical methods are deterministic.
// kaggle: name of the Kaggle team under which the model was submitted; if that team is on the Kaggle
// leaderboard, its Kaggle score is shown instead of the paper value.
window.PAPER_BASELINES = {
  models: [
    { name: "KAN",        family: "pointwise", rmse: 0.0035207, kaggle: "KAN" },
    { name: "MLPG",       family: "pointwise", rmse: 0.0036828 },
    { name: "MLP",        family: "pointwise", rmse: 0.0039565, kaggle: "MLP Vanilla" },
    { name: "DiT",        family: "global",    rmse: 0.0065162, kaggle: "Diffusion model" },
    { name: "GUNET",      family: "global",    rmse: 0.0086900 },
    { name: "Isomap+RBF", family: "classical", rmse: 0.0092766 },
    { name: "RBF",        family: "classical", rmse: 0.0103676 },
    { name: "POD+RBF",    family: "classical", rmse: 0.0103715 },
    { name: "Linear",     family: "classical", rmse: 0.0248259 },
    { name: "k-NN",       family: "classical", rmse: 0.0285601 }
  ],
  // example submissions of the Kaggle competition (tutorials), labelled as such
  kaggleExamples: ["XGBoost tutorial", "All zeros sample submission"]
};
