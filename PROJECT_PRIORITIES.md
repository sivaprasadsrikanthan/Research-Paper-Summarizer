<!-- Record the requested improvement priorities and execution order.
This roadmap is planning context; README documents current validation gaps. -->
# Project improvement priorities

Start with compatibility and PDF handling. Test the app end to end before deployment.

1. **Fix compatibility issues.** Pin tested dependency versions and update `train.py`, especially its ROUGE calculation and Transformers arguments that may fail with newer versions.
2. **Handle PDF errors.** Show useful messages for scanned, empty, encrypted, or invalid PDFs. Delete temporary uploads after processing, including when processing fails.
3. **Improve long-paper summaries.** Use tokenizer-aware chunk limits and recursive summarization so combined chunk summaries are not simply truncated.
4. **Validate summary settings.** Prevent invalid token overlap and minimum/maximum summary lengths.
5. **Add basic tests.** Cover PDF extraction, text cleaning, chunk boundaries, and error handling.
6. **Improve setup documentation.** Document the Python version, virtual environment setup, model download, and hardware requirements.
7. **Prepare deployment.** Choose hosting with enough memory, then add upload limits and clear privacy information.

## Execution order

- First: compatibility fixes and robust PDF handling.
- Next: summary quality, settings validation, tests, and setup documentation.
- Before deployment: test the app end to end, including failure cases, and complete hosting, upload-limit, and privacy preparation.

This file records planned work; the items above have not yet been implemented or validated.

