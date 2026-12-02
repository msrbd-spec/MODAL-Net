# review1_outputs/: upload folder for the Review-1 server results

Upload **`paper_inputs_review1.zip`** here, made on the server by `bash review1_runs/collect_review1_outputs.sh`.

- **GitHub web upload:** open this folder on github.com → *Add file* → *Upload files* → drop the zip → commit to `main`.
- **Size limit:** the browser allows at most **25 MB per file**.
  - If the zip is bigger, split it on the server first:
    ```bash
    split -b 20m paper_inputs_review1.zip paper_inputs_review1.zip.part_
    ```
  - Then upload all the `paper_inputs_review1.zip.part_*` files here.
  - On the Mac, join them back with:
    ```bash
    cat paper_inputs_review1.zip.part_* > paper_inputs_review1.zip
    ```
- **On the Mac, after `git pull`:**
  ```bash
  cd /Users/meheraj/Documents/MODAL-Net
  unzip -o review1_outputs/paper_inputs_review1.zip
  ```
  This puts every file under `paper_inputs/` with its server path.

The full list of files and what each answers is in `review1_runs/UPLOAD_LIST.md`.
