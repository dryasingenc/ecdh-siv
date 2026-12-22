#!/bin/bash
set -euo pipefail
# Builds OpenSSL 4.0.2 twice, as used in the paper: with assembly (default) and with no-asm (portable C).
set -e
VER=4.0.2
curl -LO https://github.com/openssl/openssl/releases/download/openssl-$VER/openssl-$VER.tar.gz
tar xzf openssl-$VER.tar.gz
cd openssl-$VER
./Configure --prefix=/opt/ossl4 --libdir=lib && make -j"$(nproc)" && make install_sw && make clean
./Configure --prefix=/opt/ossl4noasm --libdir=lib no-asm && make -j"$(nproc)" && make install_sw
