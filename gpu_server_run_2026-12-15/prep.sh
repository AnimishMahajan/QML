cd ~/qdml && mkdir -p logs && .venv/bin/python -u -m qdml.prepare --zip raw/substation.zip --out data --workers 40 --ham 12 > logs/prepare.log 2>&1; echo EXIT $? >> logs/prepare.log
