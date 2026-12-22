# Builds the C++ implementation against two OpenSSL 4.0.2 installations (see ../scripts/build_openssl.sh).
OSSL      ?= /opt/ossl4
OSSLNOASM ?= /opt/ossl4noasm
CXXFLAGS  ?= -std=c++17 -O2 -march=native -Wall

all: ecdh_siv3 ecdh_siv3_noasm

ecdh_siv3: ecdh_siv3.cpp
	$(CXX) $(CXXFLAGS) -I$(OSSL)/include $< -o $@ -L$(OSSL)/lib -Wl,-rpath,$(OSSL)/lib -lcrypto

ecdh_siv3_noasm: ecdh_siv3.cpp
	$(CXX) $(CXXFLAGS) -I$(OSSLNOASM)/include $< -o $@ -L$(OSSLNOASM)/lib -Wl,-rpath,$(OSSLNOASM)/lib -lcrypto

check: all
	./ecdh_siv3 vectors ../vectors/flat_vectors.txt
	./ecdh_siv3_noasm vectors ../vectors/flat_vectors.txt

clean:
	rm -f ecdh_siv3 ecdh_siv3_noasm
