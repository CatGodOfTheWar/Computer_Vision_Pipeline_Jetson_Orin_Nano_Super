#!/bin/bash

# Curățăm cache-ul (opțional, bun pentru debugging la început)
rm -rf ~/.cache/gstreamer-1.0/

# Intrăm în folderul python și rulăm
echo "Pornire aplicatie DeepStream cu YOLOv11..."
python3 python_src/test.py