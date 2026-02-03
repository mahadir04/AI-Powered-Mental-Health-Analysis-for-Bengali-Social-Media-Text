==================================================
MENTAL HEALTH DETECTION MODELS
==================================================

Models available: ['xgb', 'rf']
Classes: [np.str_('anger'), np.str_('anxiety'), np.str_('depression'), np.str_('loneliness'), np.str_('neutral'), np.str_('stress')]
Training date: 2026-02-03 21:53:07.021405

Usage:
1. Load label_encoder.pkl first
2. Load appropriate vectorizer (tfidf_*.pkl)
3. Load model (*_model.pkl)
4. Transform text with vectorizer
5. Predict with model
6. Inverse transform labels
