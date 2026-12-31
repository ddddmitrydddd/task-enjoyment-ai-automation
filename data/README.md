# Data acquisition (Project 5)
Obtain the six historical source files separately and place them in analysis/ with exact local filenames:

| Local filename | Source |
|---|---|
| domain_worker_desires (1).csv | https://huggingface.co/datasets/SALT-NLP/WORKBank/tree/main/worker_data (download domain_worker_desires.csv and rename) |
| domain_worker_metadata.csv | same worker_data folder |
| expert_rated_technological_capability.csv | https://huggingface.co/datasets/SALT-NLP/WORKBank/tree/main/expert_ratings |
| task_statement_with_metadata.csv | https://huggingface.co/datasets/SALT-NLP/WORKBank/tree/main/task_data |
| db_29_2_text.zip | https://www.onetcenter.org/db_releases.html (29.2, Text) |
| workbank-main.zip | https://github.com/SALT-NLP/workbank (historical commit 6845ff511612c930419d25f300d9580290659003; codebook and provenance only) |

Exact historical contents are identified by 5-input-sha256.txt; current WORKBank downloads may serve revised files. The original Hugging Face commit was not logged; a new download is not guaranteed byte-identical. The GitHub ZIP is hashed by historical integration but not used in estimates. If exact hashes differ, retrieve retained original downloads; do not silently substitute new data. If only the GitHub ZIP differs, inspect the codebook and document the provenance change before modifying the hash gate.

No source dataset, worker or expert identifiers, free text, source codebook, source repository, or paper PDF is redistributed in final packages. WORKBank redistribution permissions were not established. O*NET v29.2 is CC BY 4.0: https://www.onetcenter.org/license_db.html. Store original downloads locally in accordance with their terms.
