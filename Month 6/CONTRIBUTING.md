# Contributing Guidelines

1. **Fork & Branch:** Create a feature branch from `main` (`git checkout -b feature/your-feature`).
2. **Environment Setup:** Install dependencies with `pip install -r requirements.txt`.
3. **Code & Testing Standards:**
   - Keep preprocessing transformations inside `src/preprocess.py` to prevent data leakage.
   - Validate all API request/response schemas in `backend/schemas.py`.
   - Ensure `pytest -v` passes (`5/5`) before opening a pull request.
4. **Pull Request:** Submit a clear summary of changes, updated metrics (if model parameters changed), and test results.
