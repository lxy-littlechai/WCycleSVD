DIR=$(shell pwd)
MKLROOT=/home/luanxinya/.conda/envs/gpu

start: src/test.cu magma_test/ma_svd.cu
	nvcc src/test.cu -o test -I$(DIR)/src -w -lcusolver -lcublas -lnvidia-ml
	

