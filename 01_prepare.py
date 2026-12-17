"""Rebuild the pinned Home-fire split from the three release ZIPs once."""
from tempfile import TemporaryDirectory
from pathlib import Path

from firewatch.home import DATA, DEST, SPLITS, scan, audit, materialize
from firewatch.integrity import verify
from firewatch.protocol import check_inputs


def main():
    check_inputs(None,archives=True)
    if not DEST.exists():
        with TemporaryDirectory(dir=DATA) as tmp:
            folder = Path(tmp)/"home"
            folder.mkdir()
            materialize(folder,*audit(*scan()))
            check_inputs(folder)
            verify(folder,SPLITS)
            folder.rename(DEST)
    else:
        check_inputs()
        verify(DEST,SPLITS)
    print("Verified", DEST, "See audit.json and excluded.csv")


if __name__=="__main__":
    main()
