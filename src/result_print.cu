#ifndef RESULT_PRINT
#define RESULT_PRINT

#include <string>
#include <iostream>

void print_matrix(float* m, int h, int w, std::string path){
    FILE* fp;
    fp = fopen(path.c_str(), "w");
    // fp = fopen(path.c_str(), "a+");
    
    // row major
    for(int i=0; i<h; i++){
        for(int j=0; j<w; j++){
            // fprintf(fp, "%e ", m[i * w + j]);
            fprintf(fp, "%f ", m[i * w + j]);
        }
        fprintf(fp, "\n");
    }
    
    // column major
    // for(int i=0; i<h; i++){
    //     for(int j=0; j<w; j++){
    //         fprintf(fp, "%f ", m[j * h + i]);
    //     }
    //     fprintf(fp, "\n");
    // }
    
    fprintf(fp, "\n");
    fclose(fp);
}

void print_int_matrix(unsigned int* m, int h, int w, std::string path){
    FILE* fp;
    fp = fopen(path.c_str(), "a+");

    for(int i=0; i<h; i++){
        for(int j=0; j<w; j++){
            fprintf(fp, "%d ", m[i * w + j]);
        }
        fprintf(fp, "\n");
    }

    fprintf(fp, "\n");
    fclose(fp);
}

// <<<1, size>>>
__global__ void expand_U(float* dev_U, float* dev_diag, int size){
	int tid = threadIdx.x;
	float diag = dev_diag[tid];
	for(int i=0; i<size; i++)
        dev_U[tid*size + i] *= diag;

	// dev_U[i*size + tid] *= diag;
}
#endif