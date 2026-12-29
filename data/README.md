# Data (not stored in git)

Download the NASA C-MAPSS dataset (the file `CMAPSSData.zip`, which your team already has) and copy these three files into `data/raw/`:

    data/raw/train_FD001.txt     20,631 rows, 100 engines run to failure
    data/raw/test_FD001.txt      13,096 rows, 100 engines cut off before failure
    data/raw/RUL_FD001.txt       100 numbers: the true remaining life of each test engine

Quick check (should print 20631 and 13096):

    python -c "print(sum(1 for _ in open('data/raw/train_FD001.txt')), sum(1 for _ in open('data/raw/test_FD001.txt')))"

The raw files are public, but they are not committed so that the repository stays small. Processed files are created by `src/data` (see docs/INTERFACES.md).
