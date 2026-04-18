#!/bin/bash
cd "$(dirname "$0")"
echo "Starting Zhihu Sentiment Dashboard..."
sleep 1 && open http://127.0.0.1:8000 &
/opt/homebrew/Caskroom/miniconda/base/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
