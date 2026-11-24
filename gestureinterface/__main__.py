"""Entry point: ``python -m gestureinterface``."""

import sys

from gestureinterface.demo import main

if __name__ == "__main__":
    # The debug stream is usually piped through ``tee``. With a pipe stdout is
    # block-buffered, so a crash or kill on exit (the Qt window teardown is the usual
    # suspect) throws away every line printed during the run. Line buffering costs
    # nothing here because diagnostics are printed only when the window changes.
    sys.stdout.reconfigure(line_buffering=True)
    main()
