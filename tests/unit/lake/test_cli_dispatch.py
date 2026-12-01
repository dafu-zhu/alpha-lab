import sys
from unittest import mock

from alphalab import cli


def test_cli_dispatch_keeps_legacy_flags(monkeypatch):
    # legacy flag invocation -> legacy parser, new dispatcher untouched
    monkeypatch.setattr(sys, "argv", ["alab", "--master"])
    with mock.patch.object(cli, "_run_subcommand") as sub, \
         mock.patch.object(cli, "_build_master") as master, \
         mock.patch("alphalab.utils.logger.setup_logger"):
        cli.main()
    sub.assert_not_called()
    master.assert_called_once()

    # lake verify -> new parser, legacy handlers untouched
    monkeypatch.setattr(sys, "argv", ["alab", "lake", "verify"])
    with mock.patch.object(cli, "_build_master") as master, \
         mock.patch.object(cli, "_download") as download, \
         mock.patch("alphalab.lake.verify.cli_verify", return_value=0) as verify:
        code = cli.main()
    verify.assert_called_once()
    master.assert_not_called()
    download.assert_not_called()
    assert code == 0
