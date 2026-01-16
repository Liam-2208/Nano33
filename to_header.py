# to_header.py
# Usage: python to_header.py motion_int8.tflite arduino/tiny_motion_nano33/model_data.h g_motion_model
# Liam-2208
import sys

data = open(sys.argv[1], "rb").read()
name = sys.argv[3]
with open(sys.argv[2], "w") as f:
    f.write("#pragma once #include <stdint.h>")
    f.write("const unsigned char " + name + "[] = {")
    for i, b in enumerate(data):
        if i % 12 == 0:
            f.write(" \n ")
            f.write(f"0x{b:02x}, ")
        
        if i % 12 == 11:
            f.write("\n")
            f.write("")
            f.write("const unsigned int " + name + "_len = " + str(len(data)) + "; \n")