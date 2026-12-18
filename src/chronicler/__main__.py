"""Allow ``python -m chronicler`` to run the CLI."""

from chronicler.cli import main

raise SystemExit(main())
