#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <chrono>

#include "matrix_generate.hpp"
#include "utils.cu"
#include "large_matrix_svd.cu"
#include "small_matrix_svd.cu"
#include "cusolver_svd.cu"

using namespace std;
using namespace std::chrono;

// TODO: need GPU kernel !
float get_residual(float* host_A, float* dev_U, float* dev_diag, float* dev_V, int size){
    float* host_U = (float*)malloc(sizeof(float)*size*size);
    float* host_diag = (float*)malloc(sizeof(float) * size);
    float* host_V = (float*)malloc(sizeof(float)*size*size);

    cudaMemcpy(host_U, dev_U, sizeof(float)* size*size, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_diag, dev_diag, sizeof(float) * size, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_V, dev_V, sizeof(float)* size*size, cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    float* host_cA;
    host_cA = (float*)malloc(sizeof(float) * size * size);
    memset(host_cA, 0, 512*512*sizeof(float));

    // host_cA = UDV^T
    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++) {
            float tt = 0;
            for (int z = 0; z < size; z++) {
                tt += host_U[z * size + i] * host_diag[z] * host_V[z * size + j];
            }
            host_cA[j*size + i] = tt;
        }
    }
    
    // get A_Fnorm
    float A_Fnorm = 0;
    for(int i=0; i<size*size; i++){
        A_Fnorm += host_A[i] * host_A[i];
    }
    A_Fnorm = sqrtf(A_Fnorm);
    // printf("A_fnorm:%f\n", A_Fnorm);

    // residual = || host_cA - A || / || A ||
    float residual = 0;
    for(int i=0; i<size*size; i++){
        host_cA[i] -= host_A[i];
        residual += host_cA[i] * host_cA[i];
    }
    residual = sqrtf(residual) / A_Fnorm;
    return residual;
}


// fig 1
// (one-side jacobi)svd A_ij(in shared memory) vs. (two-side jacobi)evd B_ij vs. (one-side jacobi)svd A_ij(in global memory)
void test1(){
    int h_array[2] = {32, 16};
    int w_array[2] = {512, 256};
    float time_result[12];
    for(int iter1=0; iter1<2; iter1++){
        for(int iter2=0; iter2<2; iter2++){
            int batch = 1;
            int height = h_array[iter1];
            int width = w_array[iter2];
            int minmn = height > width ? width : height;
            int shape[3] = {batch, height, width};
            
            float* host_A = (float*)malloc(sizeof(float) * height * width);
            string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";
            
            // read in host A
            FILE* A_fp = fopen(matrix_path1.data(), "r");
            if(A_fp==NULL){
                generate_matrix(height, width);
                A_fp = fopen(matrix_path1.data(), "r");
                if(A_fp==NULL){
                    printf("open file falied\n");
                    return ;
                }
            }
            for(int i=0; i < height*width; i++){
                // TODO: fix this, what???
                // if(iter1 == 1 && i % 32 >= 16)
                //     host_A[i] = 0;
                // else
                    fscanf(A_fp, "%f", &host_A[i]);
            }
            fclose(A_fp);

            int th = height;
            int tw = height;
            float *dev_A;
            cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
            for(int i=0; i<batch; i++){
                cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
            }

            float *dev_U, *dev_V, *dev_diag;
            cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
            cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
            cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

            float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time

            test_result[0] = 3.0;
            svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, th, tw, test_result);
            time_result[iter1*2+iter2] =  test_result[1];

            test_result[0] = 6.0;
            svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, th, tw, test_result);
            time_result[4 + iter1*2+iter2] =  test_result[1];

            test_result[0] = 3.5;
            svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, th, tw, test_result);
            time_result[8 + iter1*2+iter2] =  test_result[1];

            cudaFree(dev_A);
            cudaFree(dev_U);
            cudaFree(dev_V);
            cudaFree(dev_diag);
            cudaDeviceReset();
        }
    }
    printf("size:        32×256  32×512  16×256  16×512\n");
    printf("SVD A_ij sm: %.3lf   %.3lf   %.3lf   %.3lf\n", time_result[1], time_result[0], time_result[3], time_result[2]);
    printf("EVD B_ij   : %.3lf   %.3lf   %.3lf   %.3lf\n", time_result[5], time_result[4], time_result[7], time_result[6]);
    printf("SVD A_ij gm: %.3lf   %.3lf   %.3lf   %.3lf\n", time_result[9], time_result[8], time_result[11], time_result[10]);
    return;
}

// fig 2
// tile_w(16-96) affect time, sweeps, rotations
void test2(int iter_in = 0){
    int tw_array[5] = {16, 32, 48, 64, 96};
    int sweeps[5] = {0, 0, 0, 0, 0};
    float result[5] = {0, 0, 0, 0, 0};
    int batch = 100;
    int height = 1536;
    int width = 1536;
    int minmn = height > width ? width : height;
    int shape[3] = {batch, height, width};
    
    float* host_A = (float*)malloc(sizeof(float) * height * width);
    string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";
    
    // read in host A
    FILE* A_fp = fopen(matrix_path1.data(), "r");
    if(A_fp==NULL){
        generate_matrix(height, width);
        A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            printf("open file falied\n");
            return ;
        }
    }
    for(int i=0; i < height*width; i++){
        fscanf(A_fp, "%f", &host_A[i]);
    }
    fclose(A_fp);

    int th=32;
    int tw=tw_array[iter_in];
    float *dev_A;
    cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
    for(int i=0; i<batch; i++){
        cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
    }

    float *dev_U, *dev_V, *dev_diag;
    cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
    cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
    cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

    float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
    test_result[0] = 4.0;
    svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, th, tw, test_result);

    result[iter_in] =  test_result[1];
    sweeps[iter_in] = (int)test_result[3];

    cudaFree(dev_A);
    cudaFree(dev_U);
    cudaFree(dev_V);
    cudaFree(dev_diag);
    cudaDeviceReset();

    free(host_A);
    // printf result
    printf("w= %d: sweeps: %d, rotations:%d, svd time:%f\n", tw_array[iter_in], sweeps[iter_in], 2*(width / tw_array[iter_in])-1, result[iter_in]);
}

// table 1 
// 256 512 matrix Brute-Force search the optimal th-tw
void test3(){
    int tw_array[4] = {8, 16, 32, 48};
    int th_array[5] = {32, 64, 128, 256, 512};
    float time_result[20];

    // 256*256
    if(true){
        int batch = 100;
        int height = 256;
        int width = 256;
        int minmn = height > width ? width : height;
        int shape[3] = {batch, height, width};
        
        // load A
        float* host_A = (float*)malloc(sizeof(float) * height * width);
        string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";
        
        // read in host A
        FILE* A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            generate_matrix(height, width);
            A_fp = fopen(matrix_path1.data(), "r");
            if(A_fp==NULL){
                printf("open file falied\n");
                return ;
            }
        }
        for(int i=0; i < height*width; i++){
            fscanf(A_fp, "%f", &host_A[i]);
        }
        fclose(A_fp);

        for(int iter1=0; iter1<4; iter1++){
            for(int iter2=0; iter2<4; iter2++){
                int th=th_array[iter2];
                int tw=tw_array[iter1];
                float *dev_A;
                cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
                for(int i=0; i<batch; i++){
                    cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
                }

                float *dev_U, *dev_V, *dev_diag;
                cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
                cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
                cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

                float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
                test_result[0] = 5.0;
                svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, th, tw, test_result);

                time_result[iter1*4 + iter2] =  test_result[1];

                cudaFree(dev_A);
                cudaFree(dev_U);
                cudaFree(dev_V);
                cudaFree(dev_diag);

                cudaDeviceReset();        
            }
        }
    }

    // print result 1
    printf("==================256*256==================\n");
    printf("= th     %d    %d    %d    %d\n", th_array[0], th_array[1], th_array[2], th_array[3]);
    for(int i=0; i<4; i++){
        printf("= tw %d : %.2lf  %.2lf  %.2lf  %.2lf\n", tw_array[i], time_result[i*4 + 0], time_result[i*4 + 1], time_result[i*4 + 2], time_result[i*4 + 3]);
    }

    // 512*512
    if(true){
        int batch = 100;
        int height = 512;
        int width = 512;
        int minmn = height > width ? width : height;
        int shape[3] = {batch, height, width};
        
        // load A
        float* host_A = (float*)malloc(sizeof(float) * height * width);
        string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";
        
        // read in host A
        FILE* A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            generate_matrix(height, width);
            A_fp = fopen(matrix_path1.data(), "r");
            if(A_fp==NULL){
                printf("open file falied\n");
                return ;
            }
        }
        for(int i=0; i < height*width; i++){
            fscanf(A_fp, "%f", &host_A[i]);
        }
        fclose(A_fp);

        for(int iter1=0; iter1<4; iter1++){
            for(int iter2=0; iter2<5; iter2++){
                int th=th_array[iter2];
                int tw=tw_array[iter1];
                float *dev_A;
                cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
                for(int i=0; i<batch; i++){
                    cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
                }

                float *dev_U, *dev_V, *dev_diag;
                cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
                cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
                cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

                float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
                test_result[0] = 5.0;
                svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, th, tw, test_result);

                time_result[iter1*5 + iter2] =  test_result[1];

                cudaFree(dev_A);
                cudaFree(dev_U);
                cudaFree(dev_V);
                cudaFree(dev_diag);

                cudaDeviceReset();        
            }
        }
    }

    // print result 2
    printf("==================512*512==================\n");
    printf("= th     %d    %d    %d    %d    %d\n", th_array[0], th_array[1], th_array[2], th_array[3], th_array[4]);
    for(int i=0; i<4; i++){
        printf("= tw %d : %.2lf  %.2lf  %.2lf  %.2lf  %.2lf\n", tw_array[i], time_result[i*4 + 0], time_result[i*4 + 1], time_result[i*4 + 2], time_result[i*4 + 3], time_result[i*4 + 4]);
    }

    return;
}

// fig 7
// TODO: printf table like result
// W-cycle SVD for improvement over cuSOLVER (small matrix)
void test4(){
    vector<int> shape_array1 = {8, 16, 24, 32};
    vector<int> shape_array2 = {32};
    vector<int> batch_array = {100, 500, 1000, 5000};

    for(int iter1=0; iter1<shape_array1.size(); iter1++){
        for(int iter2=0; iter2<shape_array2.size(); iter2++){
            for(int iter3=0; iter3<batch_array.size(); iter3++){
                // height < width
                if(true)
                {
                    int batch = batch_array[iter3];
                    int height = shape_array1[iter1];
                    int width = shape_array2[iter2];
                    int shape[3] = {batch, height, width};
                    int minmn = height > width ? width : height;
                    
                    float* host_A = (float*)malloc(sizeof(float) * height * width);

                    string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";   // in case
                    // read in host A
                    FILE* A_fp = fopen(matrix_path1.data(), "r");
                    if(A_fp==NULL){
                        generate_matrix(height, width);
                        A_fp = fopen(matrix_path1.data(), "r");
                        if(A_fp==NULL){
                            printf("open file falied\n");
                            return ;
                        }
                    }

                    for(int i=0; i < height*width; i++){
                        fscanf(A_fp, "%f", &host_A[i]);
                    }
                    fclose(A_fp);
                    
                    // copy to device
                    float *dev_A;
                    cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);

                    for(int i=0; i<batch; i++){
                        cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
                    }

                    // do svd
                    float *dev_U, *dev_V, *dev_diag;
                    cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
                    cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
                    cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

                    float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time

                    test_result[0] = 2.0;
                    
                    svd_small_matrix(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
                    cusolver_svd_batched(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
                    printf("matrix:%d×%d×%d, speedup over cusolver: %f/%f = %f\n", batch, height, width, test_result[2], test_result[1], test_result[2]/test_result[1]); 

                    free(host_A);
                    cudaFree(dev_A);
                    cudaFree(dev_U);
                    cudaFree(dev_V);
                    cudaFree(dev_diag);
                    cudaDeviceReset();
                    // break;
                
                }           
                
                if(iter1 != 3)
                {
                    int batch = batch_array[iter3];
                    int width = shape_array1[iter1];
                    int height = shape_array2[iter2];
                    int shape[3] = {batch, height, width};
                    int minmn = height > width ? width : height;
                    
                    float* host_A = (float*)malloc(sizeof(float) * height * width);

                    string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";   // in case
                    // read in host A
                    FILE* A_fp = fopen(matrix_path1.data(), "r");
                    if(A_fp==NULL){
                        generate_matrix(height, width);
                        A_fp = fopen(matrix_path1.data(), "r");
                        if(A_fp==NULL){
                            printf("open file falied\n");
                            return ;
                        }
                    }

                    for(int i=0; i < height*width; i++){
                        fscanf(A_fp, "%f", &host_A[i]);
                    }

                    fclose(A_fp);
                    
                    // copy to device
                    float *dev_A;
                    cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
                    

                    for(int i=0; i<batch; i++){
                        cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
                    }

                    // do svd
                    float *dev_U, *dev_V, *dev_diag;
                    cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
                    cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
                    cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

                    float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time

                    test_result[0] = 2.0;
                    svd_small_matrix(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
                    cusolver_svd_batched(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
                    printf("matrix:%d×%d×%d, speedup over cusolver: %f/%f = %f\n", batch, height, width, test_result[2], test_result[1], test_result[2]/test_result[1]); 

                    free(host_A);
                    cudaFree(dev_A);
                    cudaFree(dev_U);
                    cudaFree(dev_V);
                    cudaFree(dev_diag);
                    cudaDeviceReset();
                
                }
                
                if(iter1 != 3)
                {
                    int batch = batch_array[iter3];
                    int height = shape_array1[iter1];
                    int width = shape_array1[iter1];
                    int shape[3] = {batch, height, width};
                    int minmn = height > width ? width : height;
                    
                    float* host_A = (float*)malloc(sizeof(float) * height * width);

                    string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";   // in case
                    // read in host A
                    FILE* A_fp = fopen(matrix_path1.data(), "r");
                    if(A_fp==NULL){
                        generate_matrix(height, width);
                        A_fp = fopen(matrix_path1.data(), "r");
                        if(A_fp==NULL){
                            printf("open file falied\n");
                            return ;
                        }
                    }

                    for(int i=0; i < height*width; i++){
                        fscanf(A_fp, "%f", &host_A[i]);
                    }

                    fclose(A_fp);
                    
                    // copy to device
                    float *dev_A;
                    cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
                    

                    for(int i=0; i<batch; i++){
                        cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
                    }

                    // do svd
                    float *dev_U, *dev_V, *dev_diag;
                    cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
                    cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
                    cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

                    float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time

                    test_result[0] = 2.0;
                    svd_small_matrix(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
                    cusolver_svd_batched(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
                    printf("matrix:%d×%d×%d, speedup over cusolver: %f/%f = %f\n", batch, height, width, test_result[2], test_result[1], test_result[2]/test_result[1]); 

                    free(host_A);
                    cudaFree(dev_A);
                    cudaFree(dev_U);
                    cudaFree(dev_V);
                    cudaFree(dev_diag);
                    cudaDeviceReset();                             
                }
                printf("====================================\n");
            }
        }
    }
}

// fig 8 a
// 1 batch larget matrix svd test(500-10000), please make sure matrix are generated before this test
void test5(){
    vector<int> shape_array1 = {500, 1000, 2000, 4000, 5000, 8000, 10000};

    for(int iter1=0; iter1<shape_array1.size(); iter1++){
        // height < width
        if(true)
        {
            int batch = 1;
            int height = shape_array1[iter1];
            int width = shape_array1[iter1];
            int shape[3] = {batch, height, width};
            int minmn = height > width ? width : height;
            
            float* host_A = (float*)malloc(sizeof(float) * height * width);

            string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";   // in case
            // read in host A
            FILE* A_fp = fopen(matrix_path1.data(), "r");
            if(A_fp==NULL){
                generate_matrix(height, width);
                A_fp = fopen(matrix_path1.data(), "r");
                if(A_fp==NULL){
                    printf("open file falied\n");
                    return ;
                }
            }

            for(int i=0; i < height*width; i++){
                fscanf(A_fp, "%f", &host_A[i]);
            }

            fclose(A_fp);
            
            // copy to device
            float *dev_A;
            cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);      

            for(int i=0; i<batch; i++){
                cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
            }

            // do svd
            float *dev_U, *dev_V, *dev_diag;
            cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
            cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
            cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

            float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
            test_result[0] = 2.0;
            
            svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, 0, 0, test_result);

            cusolver_svd(dev_A, shape, dev_diag, dev_U, dev_V, test_result);

            printf("matrix:%d×%d×%d, speedup over cusolver: %f/%f = %f\n", batch, height, width, test_result[2], test_result[1], test_result[2]/test_result[1]);

            free(host_A);
            cudaFree(dev_A);
            cudaFree(dev_U);
            cudaFree(dev_V);
            cudaFree(dev_diag);
            cudaDeviceReset();
        }           
        printf("====================================\n");
        // break;
    }
}

// fig 8 b
// W-cycle SVD for improvement over cuSOLVER (large matrix)
void test6(){
    vector<int> shape_array1 = {64, 128, 256, 512, 1024};
    vector<int> shape_array2 = {1024};
    vector<int> batch_array = {10};

    for(int iter1=0; iter1<shape_array1.size(); iter1++){
        for(int iter2=0; iter2<shape_array2.size(); iter2++){
            for(int iter3=0; iter3<batch_array.size(); iter3++){
                // height < width
                if(true)
                {
                    int batch = batch_array[iter3];
                    int height = shape_array1[iter1];
                    int width = shape_array2[iter2];
                    int shape[3] = {batch, height, width};
                    int minmn = height > width ? width : height;
                    
                    float* host_A = (float*)malloc(sizeof(float) * height * width);
                    string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";
                    
                    // load host A
                    FILE* A_fp = fopen(matrix_path1.data(), "r");
                    if(A_fp==NULL){
                        generate_matrix(height, width);
                        A_fp = fopen(matrix_path1.data(), "r");
                        if(A_fp==NULL){
                            printf("open file falied\n");
                            return ;
                        }
                    }

                    for(int i=0; i < height*width; i++){
                        fscanf(A_fp, "%f", &host_A[i]);
                    }

                    fclose(A_fp);
                    
                    // copy to device
                    float *dev_A;
                    cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
                    

                    for(int i=0; i<batch; i++){
                        cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
                    }

                    // do svd
                    float *dev_U, *dev_V, *dev_diag;
                    cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
                    cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
                    cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

                    float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time

                    test_result[0] = 2.0;
                    svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, 0, 0, test_result);
                    cusolver_svd(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
                    printf("matrix:%d×%d×%d, speedup over cusolver: %f/%f = %f\n", batch, height, width, test_result[2], test_result[1], test_result[2]/test_result[1]); 

                    free(host_A);
                    cudaFree(dev_A);
                    cudaFree(dev_U);
                    cudaFree(dev_V);
                    cudaFree(dev_diag);
                    cudaDeviceReset();
                }           
                
                if(iter1 != 4)
                {
                    int batch = batch_array[iter3];
                    int width = shape_array1[iter1];
                    int height = shape_array2[iter2];
                    int shape[3] = {batch, height, width};
                    int minmn = height > width ? width : height;
                    
                    float* host_A = (float*)malloc(sizeof(float) * height * width);

                    string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";

                    // load host A
                    FILE* A_fp = fopen(matrix_path1.data(), "r");
                    if(A_fp==NULL){
                        generate_matrix(height, width);
                        A_fp = fopen(matrix_path1.data(), "r");
                        if(A_fp==NULL){
                            printf("open/write file falied\n");
                            return ;
                        }
                    }

                    for(int i=0; i < height*width; i++){
                        fscanf(A_fp, "%f", &host_A[i]);
                    }

                    fclose(A_fp);
                    
                    // copy to device
                    float *dev_A;
                    cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);                  

                    for(int i=0; i<batch; i++){
                        cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
                    }

                    // do svd
                    float *dev_U, *dev_V, *dev_diag;
                    cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
                    cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
                    cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

                    float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time

                    test_result[0] = 2.0;
                    svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, 0, 0, test_result);
                    cusolver_svd(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
                    printf("matrix:%d×%d×%d, speedup over cusolver: %f/%f = %f\n", batch, height, width, test_result[2], test_result[1], test_result[2]/test_result[1]); 

                    free(host_A);
                    cudaFree(dev_A);
                    cudaFree(dev_U);
                    cudaFree(dev_V);
                    cudaFree(dev_diag);
                    cudaDeviceReset();
                
                }
                
                if(iter1 != 4)
                {
                    int batch = batch_array[iter3];
                    int height = shape_array1[iter1];
                    int width = shape_array1[iter1];
                    int shape[3] = {batch, height, width};
                    int minmn = height > width ? width : height;
                    
                    float* host_A = (float*)malloc(sizeof(float) * height * width);

                    string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";
                    // read in host A
                    FILE* A_fp = fopen(matrix_path1.data(), "r");

                    if(A_fp==NULL){
                        generate_matrix(height, width);
                        A_fp = fopen(matrix_path1.data(), "r");
                        if(A_fp==NULL){
                            printf("open file falied\n");
                            return ;
                        }
                    }

                    for(int i=0; i < height*width; i++){
                        fscanf(A_fp, "%f", &host_A[i]);
                    }

                    fclose(A_fp);
                    
                    // copy to device
                    float *dev_A;
                    cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
                    
                    for(int i=0; i<batch; i++){
                        cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
                    }

                    // do svd
                    float *dev_U, *dev_V, *dev_diag;
                    cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
                    cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
                    cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

                    float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time

                    test_result[0] = 2.0;
                    
                    svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, 0, 0, test_result);
                    cusolver_svd(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
                    printf("matrix:%d×%d×%d, speedup over cusolver: %f/%f = %f\n", batch, height, width, test_result[2], test_result[1], test_result[2]/test_result[1]); 

                    free(host_A);
                    cudaFree(dev_A);
                    cudaFree(dev_U);
                    cudaFree(dev_V);
                    cudaFree(dev_diag);
                    cudaDeviceReset();
                                
                }
            
                printf("====================================\n");
            }
        }
    }
}

// small
void test7_1(){
    int shape_array[4] = {8, 16, 24, 32};
    int batch_array[3] = {10, 100, 500};
    
    system("./magma_test/ma 1");
    
    printf("================our svd - small matrix===============\n");
   
    for(int iter1=0; iter1<3; iter1++){
        float time_re[4] = {0, 0, 0, 0};
        for(int iter2=0; iter2<4; iter2++){
            int batch = batch_array[iter1];
            int height = shape_array[iter2];
            int width = height;
            int shape[3] = {batch, height, width};
            int minmn = height > width ? width : height;
            
            float* host_A = (float*)malloc(sizeof(float) * height * width);

            string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";   // in case
            // read in host A
            FILE* A_fp = fopen(matrix_path1.data(), "r");
            if(A_fp==NULL){
                generate_matrix(height, width);
                A_fp = fopen(matrix_path1.data(), "r");
                if(A_fp==NULL){
                    printf("open file falied\n");
                    return ;
                }
            }

            for(int i=0; i < height*width; i++){
                fscanf(A_fp, "%f", &host_A[i]);
            }
            fclose(A_fp);
            
            steady_clock::time_point t1 = steady_clock::now();
            
            // copy to device
            float *dev_A;
            cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);

            for(int i=0; i<batch; i++){
                cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
            }

            // do svd
            float *dev_U, *dev_V, *dev_diag;
            cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
            cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
            cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

            float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
            test_result[0] = 2.0;
            svd_small_matrix(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
            
            
            cudaFree(dev_A);
            cudaFree(dev_U);
            cudaFree(dev_V);
            cudaFree(dev_diag);
              
            steady_clock::time_point t2 = steady_clock::now();
            duration<float> time_span = duration_cast<duration<float>>(t2 - t1);     

            time_re[iter2] = time_span.count();
            
            free(host_A);
            cudaDeviceReset();
        }
        printf("batch %d: %.5lf %.5lf %.5lf %.5lf\n", batch_array[iter1], time_re[0], time_re[1], time_re[2], time_re[3]);
    }     

}
// large, this will take a lot of time
void test7_2(){
    int shape_array[5] = {64, 128, 256, 512, 1024};
    int batch_array[3] = {10, 100, 500};
    
    system("./magma_test/ma 2");
    
    printf("================our svd - large matrix===============\n");
    
    for(int iter1=0; iter1<3; iter1++){
        float time_re[5] = {0, 0, 0, 0, 0};
        for(int iter2=0; iter2<5; iter2++){
            int batch = batch_array[iter1];
            int height = shape_array[iter2];
            int width = height;
            int shape[3] = {batch, height, width};
            int minmn = height > width ? width : height;
            
            float* host_A = (float*)malloc(sizeof(float) * height * width);

            string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";   // in case
            // read in host A
            FILE* A_fp = fopen(matrix_path1.data(), "r");
            if(A_fp==NULL){
                generate_matrix(height, width);
                A_fp = fopen(matrix_path1.data(), "r");
                if(A_fp==NULL){
                    printf("open file falied\n");
                    return ;
                }
            }

            for(int i=0; i < height*width; i++){
                fscanf(A_fp, "%f", &host_A[i]);
            }
            fclose(A_fp);
            
            steady_clock::time_point t1 = steady_clock::now();
            
            // copy to device
            float *dev_A;
            cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);

            for(int i=0; i<batch; i++){
                cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
            }

            // do svd
            float *dev_U, *dev_V, *dev_diag;
            cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
            cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
            cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

            float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
            test_result[0] = 2.0;
            svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, 0, 0, test_result);
            
            cudaFree(dev_A);
            cudaFree(dev_U);
            cudaFree(dev_V);
            cudaFree(dev_diag);
              
            steady_clock::time_point t2 = steady_clock::now();
            duration<float> time_span = duration_cast<duration<float>>(t2 - t1);     

            time_re[iter2] = time_span.count();
            
            free(host_A);
            cudaDeviceReset();
        }
        printf("batch %d: %.5lf %.5lf %.5lf %.5lf %.5lf\n", batch_array[iter1], time_re[0], time_re[1], time_re[2], time_re[3], time_re[4]);
    }     
   
}
// 1 batch huge matrix, this test will take tons of time
void test7_3(){
    int shape_array[7] = {500, 1000, 2000, 4000, 5000, 8000, 10000};
    int batch = 1;
    // system("./magma_test/ma 3");
    
    printf("================our svd - 1 batch matrix===============\n");
    printf("matix shape: 500x500  1000x1000  2000x2000  4000x4000  5000x5000  8000x8000, 10000x10000\n");
    float time_re[7] = {0, 0, 0, 0, 0, 0};
    for(int iter2=0; iter2<7; iter2++){
        int batch = 1;
        int height = shape_array[iter2];
        int width = height;
        int shape[3] = {batch, height, width};
        int minmn = height > width ? width : height;
        
        float* host_A = (float*)malloc(sizeof(float) * height * width);

        string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";   // in case
        // read in host A
        FILE* A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            generate_matrix(height, width);
            A_fp = fopen(matrix_path1.data(), "r");
            if(A_fp==NULL){
                printf("open file falied\n");
                return ;
            }
        }

        for(int i=0; i < height*width; i++){
            fscanf(A_fp, "%f", &host_A[i]);
        }
        fclose(A_fp);
        
        steady_clock::time_point t1 = steady_clock::now();
        
        // copy to device
        float *dev_A;
        cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);

        for(int i=0; i<batch; i++){
            cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
        }

        // do svd
        float *dev_U, *dev_V, *dev_diag;
        cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
        cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
        cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

        float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
        test_result[0] = 2.0;
        svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, 0, 0, test_result);
        
        cudaFree(dev_A);
        cudaFree(dev_U);
        cudaFree(dev_V);
        cudaFree(dev_diag);
            
        steady_clock::time_point t2 = steady_clock::now();
        duration<float> time_span = duration_cast<duration<float>>(t2 - t1);     

        time_re[iter2] = time_span.count();
        
        free(host_A);
        cudaDeviceReset();
    }
    printf("time   :     %.4lf    %.4lf     %.4lf     %.4lf     %.4lf     %.4lf     %.4lf\n", time_re[0], time_re[1], time_re[2], time_re[3], time_re[4], time_re[5], time_re[6]);
}

// fig 9
// 3 type matrix vs. magma
void test7(int index = 4){
    // printf("index:%d\n", index);
    if(index == 4){
        test7_1();
        test7_2();
        test7_3();
    }
    if(index == 1)
        test7_1();
    if(index == 2)
        test7_2();
    if(index == 3)
        test7_3();     
}

// table 4
// TODO: the 100 size in the paper is not right, maybe miss writed(with 64)
// batch=200, 100~512 size matrix speedup over cusolver
void test8(){
    
    int size_array[6] = {128, 256, 512, 1024, 2048, 4096};
    float cusolver_latency[6][10];
    float cusolver_throughput[6][10];
    float wcycle_latency[6][10];
    float wcycle_power[6][10];
    float wcycle_throughput[6][10];

    for(int iter=5; iter<=5; iter++){
        for(int batch=1; batch<=1; batch ++){
            int height = size_array[iter];
            int width = size_array[iter];
            int th=0, tw=0;
            int shape[3] = {batch, height, width};
            int minmn = height > width ? width : height;

            printf("matrix:%d×%d×%d\n", batch, height, width);

            float* host_A = (float*)malloc(sizeof(float) * height * width);

            string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";

            // read in host A
            FILE* A_fp = fopen(matrix_path1.data(), "r");
            if(A_fp==NULL){
                generate_matrix(height, width);
                A_fp = fopen(matrix_path1.data(), "r");
                if(A_fp==NULL){
                    printf("open file falied\n");
                    return ;
                }
            }

            for(int i=0; i < height*width; i++){
                fscanf(A_fp, "%f", &host_A[i]);
            }

            fclose(A_fp);

            float *dev_A;
            cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
            for(int i=0; i<batch; i++){
                cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
            }

            float *dev_U, *dev_V, *dev_diag;
            cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
            cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
            cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

            float test_result[4] = {9, 1.0, 1.0, 6}; // 0:tag, 1:time
            test_result[0] = 9; // specify accuracy
            //test_result[0] = 10; // specify max-sweeps
            double total_time = 0;
            double power = 0;
            
            // our svd
            // begin_power_recording(3, 1);

            // int num = 10;
            // 
            // if(height <= 48 && width <= 48){
            //     svd_small_matrix(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
            // }
            // else{
            //     for(int p = 1;p <= num;p ++){
            //         svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, th, tw, test_result);
            //         total_time += test_result[1];
            //     }
            //     test_result[1] = total_time / num;
            // }
            // power = end_power_recording();

            // printf("w-cycle svd time:%f\n", test_result[1]);
            // printf("w-cycle svd throughput:%f\n", batch/test_result[1]);
            // printf("w-cycle svd power:%f\n", power);
            
            // wcycle_latency[iter][batch] = test_result[1];
            // wcycle_power[iter][batch] = power;
            // wcycle_throughput[iter][batch] = batch/test_result[1];

            cudaMemset(dev_V, 0, sizeof(float) * width * width * batch);
            cudaMemset(dev_U, 0, sizeof(float) * height * height * batch);
            cudaMemset(dev_diag, 0, sizeof(float) * minmn * batch);


            // cusolver svd
            begin_power_recording(3, 1);
            start_sm_monitoring(3);
            total_time = 0;
            if(height <= 32 && width <= 32){
                //cusolver_svd_batched(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
            }
            else{
                cusolver_svd(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
            }
            power = end_power_recording();
            unsigned int max_sm = stop_sm_monitoring();
            
            printf("cuslover svd time:%f\n", test_result[2]); 
            printf("cuslover svd throughput:%f\n", batch/test_result[2]);
            printf("cuslover svd power:%f\n", power);
            printf("cuslover svd sm utilization:%d\n", max_sm);
            // cusolver_latency[iter][batch] = test_result[2];
            // cusolver_throughput[iter][batch] = batch/test_result[2];
            // printf("speedup: %.2fx\n", test_result[2] / test_result[1]); 
            printf("===========================\n");
            free(host_A);
            cudaFree(dev_A);
            cudaFree(dev_U);
            cudaFree(dev_V);
            cudaFree(dev_diag);
            cudaDeviceReset();
        }
        // INSERT_YOUR_CODE
        // 将结果输出到res<size>.csv文件中
        // {
        //     char res_filename[64];
        //     sprintf(res_filename, "res%d.csv", size_array[iter]); // or use minmn if desired
        //     FILE* res_fp = fopen(res_filename, "w"); // rewrite mode

        //     if(res_fp != NULL){
        //         // 第一行为Batch
        //         for(int batch=1; batch<=10; batch++){
        //             fprintf(res_fp, "%d", batch);
        //             if(batch < 10) fprintf(res_fp, ",");
        //         }
        //         fprintf(res_fp, "\n");
        //         // // 第二行为cusolver throughput
        //         // for(int batch=1; batch<=10; batch++){
        //         //     fprintf(res_fp, "%f", cusolver_throughput[iter][batch]);
        //         //     if(batch < 10) fprintf(res_fp, ",");
        //         // }
        //         // fprintf(res_fp, "\n");
        //         // 第三行为wcycle throughput
        //         for(int batch=1; batch<=10; batch++){
        //             fprintf(res_fp, "%f", wcycle_throughput[iter][batch]);
        //             if(batch < 10) fprintf(res_fp, ",");
        //         }
        //         fprintf(res_fp, "\n");
        //         for(int batch=1; batch<=10; batch++){
        //             fprintf(res_fp, "%f", wcycle_power[iter][batch]);
        //             if(batch < 10) fprintf(res_fp, ",");
        //         }
        //         fprintf(res_fp, "\n");
        //         fclose(res_fp);
        //     } else {
        //         printf("Failed to open %s for writing\n", res_filename);
        //     }
        // }
    }
    return;
}

// fig 10 a
// 1 warp or alpha warp
// TODO: different with the fig 10 a in paper
void test9(){
    int height=32, width=32;
    int batch_array[3] = {10, 100, 500};
    for(int iter1=0; iter1<3; iter1++){
        int batch = batch_array[iter1];
        int shape[3] = {batch, height, width};
        int minmn = height > width ? width : height;

        float* host_A = (float*)malloc(sizeof(float) * height * width);
        string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";

        // read in host A
        FILE* A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            generate_matrix(height, width);
            A_fp = fopen(matrix_path1.data(), "r");
            if(A_fp==NULL){
                printf("open file falied\n");
                return ;
            }
        }
        for(int i=0; i < height*width; i++){
            fscanf(A_fp, "%f", &host_A[i]);
        }

        fclose(A_fp);
        
        float *dev_A;
        cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
        for(int i=0; i<batch; i++){
            cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
        }
        float *dev_U, *dev_V, *dev_diag;
        cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
        cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
        cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

        float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
        test_result[0] = 12.0;

        // svd with 1 warp kernel 
        svd_small_matrix(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
        
        float temp = test_result[1];

        test_result[0] = 2.0;
        svd_small_matrix(dev_A, shape, dev_diag, dev_U, dev_V, test_result);

        printf("matrix:%d×%d×%d, svd 1-warp time: %f, alpha-warp time:%f\n", batch, height, width, temp, test_result[1]);

        // vector<float> re3(minmn);
        // cudaMemcpy(re3.data(), dev_diag, sizeof(float) * minmn, cudaMemcpyDeviceToHost);
        // std::sort(re3.begin(), re3.end(), std::greater<float>());
        // print_matrix(re3.data(), 32, minmn/32, "./io_files/out.txt");
        // printf("single value have been print in 'io_files/out.txt'\n");
        
        free(host_A);
        cudaFree(dev_A);
        cudaFree(dev_U);
        cudaFree(dev_V);
        cudaFree(dev_diag);
        cudaDeviceReset();
    }
    
}

// fig 10 b
// TODO: printf table like result
// serial evd kernel and parallel evd kernel
void test10(){
    int batch = 10;
    int shape_array[5] = {64, 128, 256, 512, 1024};

    for(int iter1=0; iter1<5; iter1++){
        int height = shape_array[iter1];
        int width = shape_array[iter1];
        int th=0, tw=0;
        int shape[3] = {batch, height, width};
        int minmn = height > width ? width : height;

        float* host_A = (float*)malloc(sizeof(float) * height * width);

        string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";

        // read in host A
        FILE* A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            generate_matrix(height, width);
            A_fp = fopen(matrix_path1.data(), "r");
            if(A_fp==NULL){
                printf("open file falied\n");
                return ;
            }
        }

        for(int i=0; i < height*width; i++){
            fscanf(A_fp, "%f", &host_A[i]);
        }

        fclose(A_fp);

        float *dev_A;
        cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
        for(int i=0; i<batch; i++){
            cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
        }

        float *dev_U, *dev_V, *dev_diag;
        cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
        cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
        cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

        float test_result[4] = {8.0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
        if(height<=48)
            svd_small_matrix(dev_A, shape, dev_diag, dev_U,dev_V, test_result);
        else
            svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, 0, 0, test_result);

        printf("batch size %d, parallel-evd time:%f, original-evd time:%f\n", batch*width/32, test_result[3], test_result[2]);
        free(host_A);
        cudaFree(dev_A);
        cudaFree(dev_U);
        cudaFree(dev_V);
        cudaFree(dev_diag);
        cudaDeviceReset();    
    }
}

// fig 12
// TODO: printf table like result
// test auto tuning stratgy's improve
void test13(){
    
    vector<int> size_array = {64, 128, 256, 512, 1024};
    vector<int> size_array1 = {64, 128, 256, 512, 1024};
    vector<int> batch_array = {10, 100, 500};
    
    int s1=0, s2=0;
    for(int iter1=s1; iter1<(int)size_array.size(); iter1++){
        for(int iter2=s2; iter2<(int)batch_array.size(); iter2++){

            int batch = batch_array[iter2];
            int height = size_array[iter1];
            int width = size_array1[iter1];
            int shape[3] = {batch, height, width};
            int minmn = height > width ? width : height;

            float* host_A = (float*)malloc(sizeof(float) * height * width);
            string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";
            
            // load host A
            FILE* A_fp = fopen(matrix_path1.data(), "r");
            if(A_fp==NULL){
                generate_matrix(height, width);
                A_fp = fopen(matrix_path1.data(), "r");
                if(A_fp==NULL){
                    printf("open/write file falied\n");
                    return ;
                }
            }

            for(int i=0; i < height*width; i++){
                fscanf(A_fp, "%f", &host_A[i]);
            }

            fclose(A_fp);
            
            // copy to device
            float *dev_A;
            cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
            

            for(int i=0; i<batch; i++){
                cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
            }

            // do svd
            float *dev_U, *dev_V, *dev_diag;
            cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
            cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
            cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

            
            float temp[3] = {1.0, 1.0, 1.0};
            float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time

            test_result[0] = 0.0;
            svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, 0, 0, test_result);
            temp[0] = test_result[1];

            test_result[0] = 1.0;
            svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, 0, 0, test_result);
            temp[1] = test_result[1];

            test_result[0] = 2.0;
            svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, 0, 0, test_result);
            temp[2] = test_result[1];

            
            printf("matrix:%d×%d×%d, over no tailoring:\n", batch, height, width);
            printf("tailoring on expertise speedup: %f / %f = %f\n", temp[0], temp[1], temp[0]/temp[1]);
            printf("tailoring on Auto-tuning speedup: %f / %f = %f\n", temp[0], temp[2], temp[0]/temp[2]);
            printf("==================================================================\n");

            free(host_A);
            cudaFree(dev_A);
            cudaFree(dev_U);
            cudaFree(dev_V);
            cudaFree(dev_diag);
            cudaDeviceReset();
        }
        // break;
    }
    return;
}

// table 5
// W-cycle SVD with different tailoring plans
// experiential(th=32), no tailoring(th=height), auto-tuning(auto choose th)
void test14(){
    int size_array[4] = {128, 256, 512, 1024};
    int th_array[6] = {32, 1, 32, 1, 32, 0};
    int tw_array[6] = {8, 8, 48, 48, 32, 0};
    
    float time_result[24];
    int schedule = 1;
    for(int iter1=0; iter1<4; iter1++){
        int batch = 100;
        int height = size_array[iter1];
        int width = size_array[iter1];
        int minmn = height > width ? width : height;
        int shape[3] = {batch, height, width};
        
        // load A
        float* host_A = (float*)malloc(sizeof(float) * height * width);
        string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";
        
        // read in host A
        FILE* A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            generate_matrix(height, width);
            A_fp = fopen(matrix_path1.data(), "r");
            if(A_fp==NULL){
                printf("open file falied\n");
                return ;
            }
        }
        for(int i=0; i < height*width; i++){
            fscanf(A_fp, "%f", &host_A[i]);
        }
        fclose(A_fp);

        for(int iter2=0; iter2<6; iter2++){
            int th=th_array[iter2];
            int tw=tw_array[iter2];
            if(th == 1)   th=height;
            
            float *dev_A;
            cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
            for(int i=0; i<batch; i++){
                cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
            }

            float *dev_U, *dev_V, *dev_diag;
            cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
            cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
            cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

            float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
            test_result[0] = 5.0;
            svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, th, tw, test_result);
            
            time_result[iter2*4 + iter1] = test_result[1];

            cudaFree(dev_A);
            cudaFree(dev_U);
            cudaFree(dev_V);
            cudaFree(dev_diag);

            cudaDeviceReset();
            schedule ++;
            printf("dealing... %d/24 \r", schedule);
            fflush(stdout);
        }
    }

    // print result
    printf("\nsize   %d    %d    %d    %d\n", size_array[0], size_array[1], size_array[2], size_array[3]);
    for(int i=0; i<6; i++){
        if(th_array[i]==1){
            printf("%s-%d: %.3lf  %.3lf  %.3lf  %.3lf\n", "m", tw_array[i]/2, time_result[i*4+0], time_result[i*4+1], time_result[i*4+2], time_result[i*4+3]);
        }
        else if(th_array[i]==0){
            printf("auto : %.3lf  %.3lf  %.3lf  %.3lf\n", time_result[i*4+0], time_result[i*4+1], time_result[i*4+2], time_result[i*4+3]);
        }
        else{
            printf("%d-%d: %.3lf  %.3lf  %.3lf  %.3lf\n", th_array[i], tw_array[i]/2, time_result[i*4+0], time_result[i*4+1], time_result[i*4+2], time_result[i*4+3]);
        }
    }
    return;
}

#define RANK_COUNT 5
#define MAX_BATCH 301
// table 6
// TODO: may exsist some accuracy problem
// suite sparse matrix set(size<512), speedup over cusolver
void test15(){
    int matrix_shapes[5] = {32, 64, 128, 256, 512};

    for(int i=1; i<=5; i++){
        string folder_path1 = "./data/UF_matrixset/" + to_string(i) + "/";

        float* host_A = (float*)malloc(sizeof(float)*MAX_BATCH * matrix_shapes[i-1]*matrix_shapes[i-1]);
        int probe = 0;
        int j = 0; // matrix count
        while(true){
            j ++;       
            string matrix_path1 = folder_path1 + to_string(j) + ".txt";

            FILE* matrix_fp = fopen(matrix_path1.data(), "r");
            if(matrix_fp == NULL){
                    break;
            }

            while(fscanf(matrix_fp, "%f", &host_A[probe]) != EOF && probe < MAX_BATCH * matrix_shapes[i-1]*matrix_shapes[i-1])
                probe ++;

            fclose(matrix_fp);
            if(j == MAX_BATCH)
                break;
        }

        int batch = j-1;
        if(batch==0){
            printf("no matrix loaded\n");
            return;
        }
            

        int height = matrix_shapes[i-1];
        int width = matrix_shapes[i-1];
        int shape[3] = {j-1, height, width};
        int minmn = height > width ? width : height;

        // copy to device
        float* dev_A;
        cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
        cudaMemcpy(dev_A, host_A, sizeof(float) * height * width * batch, cudaMemcpyHostToDevice);

        float *dev_U, *dev_V, *dev_diag;
        cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
        cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
        cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);
        
        // do test
        float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
        test_result[0] = 2.0;

        if(matrix_shapes[i-1] <= 32){
            svd_small_matrix(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
            cusolver_svd_batched(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
        }    
        else{
            svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, 0, 0, test_result);
            cusolver_svd(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
        }

        printf("matrix: %d×%d×%d, speedup over cusolver: %f / %f = %f\n", batch, height, width, test_result[2], test_result[1], test_result[2]/test_result[1]);
        printf("=========================================================\n");
    }
}

// these two fuctions were used by test 11 and test 12
void oursvd_prof(int batch, int shape_){
    // sudo nvprof --kernels myevd_batched_16 --metrics achieved_occupancy ./test 11 10 64   
    int height = shape_;
    int width = shape_;
    int th=0, tw=0;
    int shape[3] = {batch, height, width};
    int minmn = height > width ? width : height;

    float* host_A = (float*)malloc(sizeof(float) * height * width);

    string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";

    // read in host A
    FILE* A_fp = fopen(matrix_path1.data(), "r");
    if(A_fp==NULL){
        generate_matrix(height, width);
        A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            printf("open file falied\n");
            return ;
        }
    }

    for(int i=0; i < height*width; i++){
        fscanf(A_fp, "%f", &host_A[i]);
    }

    fclose(A_fp);

    float *dev_A;
    cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
    for(int i=0; i<batch; i++){
        cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
    }

    float *dev_U, *dev_V, *dev_diag;
    cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
    cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
    cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

    float test_result[4] = {9, 1.0, 1.0, 6.0}; // 0:tag, 1:time
    if(height<=48)
        svd_small_matrix(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
    else
        svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, 0, 0, test_result);

    // printf("case %dx%dx%d, our svd time:%f\n", batch, height, width, test_result[1]);
    free(host_A);
    cudaFree(dev_A);
    cudaFree(dev_U);
    cudaFree(dev_V);
    cudaFree(dev_diag);
    cudaDeviceReset();
}

void cusovler_prof(int batch, int shape_){
    int height = shape_;
    int width = shape_;
    int th=0, tw=0;
    int shape[3] = {batch, height, width};
    int minmn = height > width ? width : height;

    float* host_A = (float*)malloc(sizeof(float) * height * width);

    string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";

    // read in host A
    FILE* A_fp = fopen(matrix_path1.data(), "r");
    if(A_fp==NULL){
        generate_matrix(height, width);
        A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            printf("open file falied\n");
            return ;
        }
    }

    for(int i=0; i < height*width; i++){
        fscanf(A_fp, "%f", &host_A[i]);
    }

    fclose(A_fp);

    float *dev_A;
    cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
    for(int i=0; i<batch; i++){
        cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
    }

    float *dev_U, *dev_V, *dev_diag;
    cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
    cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
    cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

    float test_result[4] = {5.0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
    if(height<=32)
        cusolver_svd_batched(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
    else
        cusolver_svd(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
    // printf("case %dx%dx%d, cusolver svd time:%f\n", batch, height, width, test_result[2]);
    
    free(host_A);
    cudaFree(dev_A);
    cudaFree(dev_U);
    cudaFree(dev_V);
    cudaFree(dev_diag);
    cudaDeviceReset();
}

// reserved (result check)
void test0_ours(int height=512, int width=512){
    int batch = 10;
    int th=0, tw=0;
    int shape[3] = {batch, height, width};
    int minmn = height > width ? width : height;

    float* host_A = (float*)malloc(sizeof(float) * height * width);
    string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";

    // read in host A
    FILE* A_fp = fopen(matrix_path1.data(), "r");
    if(A_fp==NULL){
        generate_matrix(height, width);
        A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            printf("open file falied\n");
            return ;
        }
    }
    for(int i=0; i < height*width; i++){
        fscanf(A_fp, "%f", &host_A[i]);
    }

    fclose(A_fp);

    steady_clock::time_point t1 = steady_clock::now();
    
    float *dev_A;
    cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
    for(int i=0; i<batch; i++){
        cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
    }
    float *dev_U, *dev_V, *dev_diag;
    cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
    cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
    cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

    float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
    test_result[0] = 2.0;

    // our svd
    if(height <= 48 && width <= 48){
        svd_small_matrix(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
    }
    else{
        svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, th, tw, test_result);
    }
    
    vector<float> re0(minmn * batch);
    vector<float> re1(height * height * batch);
    vector<float> re2(width * width * batch);
    cudaMemcpy(re0.data(), dev_diag, sizeof(float) * minmn * batch, cudaMemcpyDeviceToHost);
    cudaMemcpy(re1.data(), dev_U, sizeof(float) * height * height * batch, cudaMemcpyDeviceToHost);
    cudaMemcpy(re2.data(), dev_V, sizeof(float) * width * width * batch, cudaMemcpyDeviceToHost);

    steady_clock::time_point t2 = steady_clock::now();
    duration<float> time_span = duration_cast<duration<float>>(t2 - t1);

    printf("matrix:%d×%d×%d, our svd total time: %f, compute time:%f\n", batch, height, width, time_span, test_result[1]);

    vector<float> re3(minmn);
    cudaMemcpy(re3.data(), dev_diag, sizeof(float) * minmn, cudaMemcpyDeviceToHost);
    std::sort(re3.begin(), re3.end(), std::greater<float>());

    print_matrix(re3.data(), 32, minmn/32, "./io_files/out.txt");

    printf("single value have been print in 'io_files/out.txt'\n");
    
    free(host_A);
    cudaFree(dev_A);
    cudaFree(dev_U);
    cudaFree(dev_V);
    cudaFree(dev_diag);
    cudaDeviceReset();
}

// reserved (result check)
void test0_cusolver(int height=512, int width=512){
    int batch = 10;

    int th=0, tw=0;
    int shape[3] = {batch, height, width};
    int minmn = height > width ? width : height;

    float* host_A = (float*)malloc(sizeof(float) * height * width);
    string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";

    // read in host A
    FILE* A_fp = fopen(matrix_path1.data(), "r");
    if(A_fp==NULL){
        generate_matrix(height, width);
        A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            printf("open file falied\n");
            return ;
        }
    }
    for(int i=0; i < height*width; i++){
        fscanf(A_fp, "%f", &host_A[i]);
    }

    fclose(A_fp);

    steady_clock::time_point t1 = steady_clock::now();
    
    float *dev_A;
    cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
    for(int i=0; i<batch; i++){
        cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
    }
    float *dev_U, *dev_V, *dev_diag;
    cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
    cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
    cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

    float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
    test_result[0] = 2.0;

    // our svd
    if(height<=32)
        cusolver_svd_batched(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
    else
        cusolver_svd(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
    
    vector<float> re0(minmn * batch);
    vector<float> re1(height * height * batch);
    vector<float> re2(width * width * batch);
    cudaMemcpy(re0.data(), dev_diag, sizeof(float) * minmn * batch, cudaMemcpyDeviceToHost);
    cudaMemcpy(re1.data(), dev_U, sizeof(float) * height * height * batch, cudaMemcpyDeviceToHost);
    cudaMemcpy(re2.data(), dev_V, sizeof(float) * width * width * batch, cudaMemcpyDeviceToHost);

    steady_clock::time_point t2 = steady_clock::now();
    duration<float> time_span = duration_cast<duration<float>>(t2 - t1);

    printf("matrix:%d×%d×%d, cusovler svd total: %f\n", batch, height, width, time_span);

    vector<float> re3(minmn);
    cudaMemcpy(re3.data(), dev_diag, sizeof(float) * minmn, cudaMemcpyDeviceToHost);
    std::sort(re3.begin(), re3.end(), std::greater<float>());

    print_matrix(re3.data(), 32, minmn/32, "./io_files/out_lib.txt");

    printf("single value have been print in 'io_files/out_lib.txt'\n");
    
    free(host_A);
    cudaFree(dev_A);
    cudaFree(dev_U);
    cudaFree(dev_V);
    cudaFree(dev_diag);
    cudaDeviceReset();
}

// 64-1024 matrix Brute-Force search the optimal th-tw
void test16(){
    vector<int> shape_array = {64, 128, 256, 384, 480, 512, 640, 768, 896, 992, 1024};
    // vector<int> shape_array = {512};
    int tw_array[4] = {8, 16, 32, 48};

    // 32*(1-16), 1024
    vector<vector<float>> time_result(4, vector<float>(20, 0));

    // for(int i=0;i<4;i++)
    //     fill(time_result[i].begin(), time_result[i].end(), 0);

    // 512*512
    for(int i=0; i<shape_array.size(); i++){
        int batch = 100;
        int height = shape_array[i];
        int width = height;
        int minmn = height > width ? width : height;
        int shape[3] = {batch, height, width};
        
        // load A
        float* host_A = (float*)malloc(sizeof(float) * height * width);
        string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";
        
        // read in host A
        FILE* A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            generate_matrix(height, width);
            A_fp = fopen(matrix_path1.data(), "r");
            if(A_fp==NULL){
                printf("open file falied\n");
                return ;
            }
        }
        for(int i=0; i < height*width; i++){
            fscanf(A_fp, "%f", &host_A[i]);
        }
        fclose(A_fp);

        int tw=0, th=height;
        vector<int> th_array(20, 0);

        th_array[0] = height;
        int deep = 0;
        while (true)
        { 
            if(th == 32 || deep == 19)
                break;
            deep ++; 
            int i = 1;
            while(deep + i < 33){
                th = ceil(height/(deep + i)/32) * 32;
                i++;
                if(th != th_array[deep-1])
                    break;
            }
            th_array[deep] = th; 
        }
        
        for(int iter1=2; iter1<4; iter1++){
            for(int iter2=0; iter2<20; iter2++){
                tw = tw_array[iter1];
                th = th_array[iter2];
                if(th == 0)
                    break;
                float *dev_A;
                cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
                for(int i=0; i<batch; i++){
                    cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
                }

                float *dev_U, *dev_V, *dev_diag;
                cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
                cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
                cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

                float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
                test_result[0] = 5.0;
                svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, th, tw, test_result);

                time_result[iter1][iter2] =  test_result[1];

                cudaFree(dev_A);
                cudaFree(dev_U);
                cudaFree(dev_V);
                cudaFree(dev_diag);

                cudaDeviceReset();
                printf("batch:%d, %dx%d tile:%dx%d done    \r",batch, height, width, th, tw);
                fflush(stdout);
            }
        }

        printf("\nmatrix:%dx%d-----------------------------------------------\n", height, width);
        for(int i=0; i<20; i++){
            if(th_array[i]==0)
                break;
            printf("       %d", th_array[i]);
        }
        printf("\n");
        for(int i=0; i<4; i++){
            if(i==0) 
                printf("tw:%d ", tw_array[i]);
            else
                printf("tw:%d", tw_array[i]);
            for(int j=0; j<20; j++){
                if(th_array[j]==0)
                    break;
                printf(" %f", time_result[i][j]);
            }
            printf("\n");
        }
        printf("\n");
    }
    return;
}

// fig 14 a
// 100x512x512 speedup over cusolver(CUDA platform)
void test17(){
    int batch = 100;
    int height = 512;
    int width = 512;
    int th=0, tw=0;
    int shape[3] = {batch, height, width};
    int minmn = height > width ? width : height;

    float* host_A = (float*)malloc(sizeof(float) * height * width);
    string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";

    // read in host A
    FILE* A_fp = fopen(matrix_path1.data(), "r");
    if(A_fp==NULL){
        generate_matrix(height, width);
        A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            printf("open file falied\n");
            return ;
        }
    }
    for(int i=0; i < height*width; i++){
        fscanf(A_fp, "%f", &host_A[i]);
    }

    fclose(A_fp);

    steady_clock::time_point t1 = steady_clock::now();
    
    float *dev_A;
    cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
    for(int i=0; i<batch; i++){
        cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
    }
    float *dev_U, *dev_V, *dev_diag;
    cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
    cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
    cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

    float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
    test_result[0] = 2.0;

    // our svd
    svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, th, tw, test_result);
    // cusolver svd
    cusolver_svd(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
    
    printf("matrix:%d×%d×%d, speedup over cusolver: %f/%f = %f\n", batch, height, width, test_result[2], test_result[1], test_result[2]/test_result[1]); 

    free(host_A);
    cudaFree(dev_A);
    cudaFree(dev_U);
    cudaFree(dev_V);
    cudaFree(dev_diag);
    cudaDeviceReset();
}

// table 7
// TODO: get_residual GPU kernel; paper's data is not correct
// accuracy and iters cusolver
void test18(){
    string matrixes[5] = {"ash331", "impcol_d", "tols340", "robot24c1_mat5", "flower_7_1"};
    for(int iter1=0; iter1<5; iter1++){
        printf("---------------matrix:%s---------------\n", matrixes[iter1].c_str());
        int batch = 1;
        int height = 512;
        int width = 512;
        int th=0, tw=0;
        int shape[3] = {batch, height, width};
        int minmn = height > width ? width : height;

        float* host_A = (float*)malloc(sizeof(float) * height * width);

        string matrix_path1 = "./data/robust_test/" + matrixes[iter1] + ".txt";

        // read in host A
        FILE* A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            printf("open file falied\n");
            return ;
        }

        for(int i=0; i < height*width; i++){
            fscanf(A_fp, "%f", &host_A[i]);
        }

        fclose(A_fp);

        // our svd
        {
            float *dev_A;
            cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
            for(int i=0; i<batch; i++){
                cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
            }

            float *dev_U, *dev_V, *dev_diag;
            cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
            cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
            cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

            float test_result[4] = {9.0, 1.0, 1.0, 12}; // 0:tag, 1:time
            svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, 0, 0, test_result);
         
            cudaFree(dev_A);
            cudaFree(dev_U);
            cudaFree(dev_V);
            cudaFree(dev_diag);
            cudaDeviceReset();
            
            // printf("tol:1e-%d, sweeps:%d\n", i, sweep_flag);
            int sweeps = (int)test_result[2];
            printf("our svd sweeps:%d\n", sweeps);
        }

        // cusovler svd
        float iter2 = 0;
        for(int i=5;i<30; i++){
            float *dev_A;
            cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
            for(int i=0; i<batch; i++){
                cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
            }

            float *dev_U, *dev_V, *dev_diag;
            cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
            cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
            cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

            float test_result[4] = {10.0, 1.0, 1.0, iter2+i}; // 0:tag, 1:time
            cusolver_svd(dev_A, shape, dev_diag, dev_U, dev_V, test_result);

            float resi = get_residual(host_A, dev_U, dev_diag, dev_V, width);

            cudaFree(dev_A);
            cudaFree(dev_U);
            cudaFree(dev_V);
            cudaFree(dev_diag);
            cudaDeviceReset();

            if(resi < 1e-12)
            {
                printf("cusolver sweeps:%d\n", (int)iter2+i);
                break;
            }
        }

        free(host_A);
    }
}

// fig 15 a
// TODO: printf table like result
// error by number of sweeps, our svd vs. cusolver svd
void test19(){
    string matrixes[1] = {"impcol_d"};
    for(int iter1=0; iter1<1; iter1++){
        printf("---------------matrix:%s---------------\n", matrixes[iter1].c_str());
        int batch = 1;
        int height = 512;
        int width = 512;
        int th=0, tw=0;
        int shape[3] = {batch, height, width};
        int minmn = height > width ? width : height;

        float* host_A = (float*)malloc(sizeof(float) * height * width);

        string matrix_path1 = "./data/robust_test/" + matrixes[iter1] + ".txt";

        // read in host A
        FILE* A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            printf("open file falied\n");
            return ;
        }
        for(int i=0; i < height*width; i++){
            fscanf(A_fp, "%f", &host_A[i]);
        }
        fclose(A_fp);
    
        for(int iter2=1; iter2<14; iter2++){
            float *dev_A;
            cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
            for(int i=0; i<batch; i++){
                cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
            }

            float *dev_U, *dev_V, *dev_diag;
            cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
            cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
            cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

            float test_result[4] = {9.0, 1.0, 1.0, iter2}; // 0:tag, 1:time
            svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, 0, 0, test_result);

            cudaFree(dev_A);
            cudaFree(dev_U);
            cudaFree(dev_V);
            cudaFree(dev_diag);
            cudaDeviceReset();

            printf("our svd: error:1e-%d, sweeps:%d\n", iter2, (int)test_result[2]);
        }

        int eflag = 1;
        for(int i=2;i<20; i++){
            float *dev_A;
            cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
            for(int i=0; i<batch; i++){
                cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
            }

            float *dev_U, *dev_V, *dev_diag;
            cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
            cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
            cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

            float test_result[4] = {10.0, 1.0, 1.0, i}; // 0:tag, 1:time
            cusolver_svd(dev_A, shape, dev_diag, dev_U, dev_V, test_result);

            float resi = get_residual(host_A, dev_U, dev_diag, dev_V, width);

            cudaFree(dev_A);
            cudaFree(dev_U);
            cudaFree(dev_V);
            cudaFree(dev_diag);
            cudaDeviceReset();
            
            
            for(int j=0; j<10; j++){
                float error = 1 * pow(10, (-1)*eflag);
                if(resi < error)
                {
                    // printf("cusolver: resi:%e, error:1e-%d, sweeps:%d\n", resi, eflag, (int)i);
                    printf("cusolver: error:1e-%d, sweeps:%d\n",eflag, (int)i);
                    eflag ++;
                }
                else
                    break;
            }

        }

        free(host_A);
    }
}

// fig 15 b
// 256x256 matrix th-tw affect converage speed
void test20(){
    int tw_array[3] = {8, 16, 32};
    int th_array[2] = {32, 64};
    int c_result[12]; // sweep and rotation count

    printf("==================256*256==================\n");
    // 512*512
    int batch = 1;
    int height = 256;
    int width = 256;
    int minmn = height > width ? width : height;
    int shape[3] = {batch, height, width};
    
    // load A
    float* host_A = (float*)malloc(sizeof(float) * height * width);
    string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";
    
    // read in host A
    FILE* A_fp = fopen(matrix_path1.data(), "r");
    if(A_fp==NULL){
        generate_matrix(height, width);
        A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            printf("open file falied\n");
            return ;
        }
    }
    for(int i=0; i < height*width; i++){
        fscanf(A_fp, "%f", &host_A[i]);
    }
    fclose(A_fp);

    for(int iter1=0; iter1<3; iter1++){
        for(int iter2=0; iter2<2; iter2++){
            int th=th_array[iter2];
            int tw=tw_array[iter1];
            float *dev_A;
            cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
            for(int i=0; i<batch; i++){
                cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
            }

            float *dev_U, *dev_V, *dev_diag;
            cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
            cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
            cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

            float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
            test_result[0] = 11.0;
            svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, th, tw, test_result, 1e-12);

            c_result[iter1*2 + iter2] =  (int)test_result[1];
            c_result[iter1*2 + iter2 + 6] =  (int)test_result[2];

            cudaFree(dev_A);
            cudaFree(dev_U);
            cudaFree(dev_V);
            cudaFree(dev_diag);

            cudaDeviceReset();        
        }
    }

    // print result 2
    printf("=  tw                        8    16    32\n");
    printf("= th=32              sweeps: %d    %d    %d\n", c_result[0], c_result[2], c_result[4]);
    printf("=       rotations per sweep: %d    %d    %d\n", c_result[6], c_result[8], c_result[10]);
    printf("= th=64              sweeps: %d    %d    %d\n", c_result[1], c_result[3], c_result[5]);
    printf("=       rotations per sweep: %d    %d    %d\n", c_result[7], c_result[9], c_result[11]);
    return;
}

// general test, input matrix and tailoring strategy, do SVD and check the result (compare to cusolver)
void test0(){
    FILE* input_fp = fopen("./io_files/in.txt", "r");
    if(input_fp == NULL){
        printf("open in.txt failed\n");
        return;
    }
    
    int batch;
    int height;
    int width;
    int th=0, tw=0;
    fscanf(input_fp, "%d %d %d %d %d", &batch, &height, &width, &th, &tw);
    fclose(input_fp);
    int shape[3] = {batch, height, width};
    int minmn = height > width ? width : height;

    printf("matrix:%d×%d×%d, tile:%d×%d\n", batch, height, width, th, tw);

    float* host_A = (float*)malloc(sizeof(float) * height * width);

    string matrix_path1 = "./data/generated_matrixes/A_h" + to_string(height) + "_w" + to_string(width)+ ".txt";

    // read in host A
    FILE* A_fp = fopen(matrix_path1.data(), "r");
    if(A_fp==NULL){
        generate_matrix(height, width);
        A_fp = fopen(matrix_path1.data(), "r");
        if(A_fp==NULL){
            printf("open file falied\n");
            return ;
        }
    }

    for(int i=0; i < height*width; i++){
        fscanf(A_fp, "%f", &host_A[i]);
    }

    fclose(A_fp);

    float *dev_A;
    cudaMalloc((void **)&dev_A, sizeof(float) * height * width * batch);
    for(int i=0; i<batch; i++){
        cudaMemcpy(dev_A + height*width*i, host_A, sizeof(float) * height * width, cudaMemcpyHostToDevice);
    }

    float *dev_U, *dev_V, *dev_diag;
    cudaMalloc((void **)&dev_diag, sizeof(float) * minmn * batch);
    cudaMalloc((void **)&dev_U, sizeof(float) * height * height * batch);
    cudaMalloc((void **)&dev_V, sizeof(float) * width * width * batch);

    float test_result[4] = {0, 1.0, 1.0, 1.0}; // 0:tag, 1:time
    test_result[0] = 2.0;

    // our svd
    if(height <= 48 && width <= 48){
        svd_small_matrix(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
    }
    else{
       svd_large_matrix(dev_A, shape, dev_diag, dev_U, dev_V, th, tw, test_result);
    }
    
    vector<float> re0(minmn * batch);
    vector<float> re1(height * height * batch);
    vector<float> re2(width * width * batch);
    cudaMemcpy(re0.data(), dev_diag, sizeof(float) * minmn * batch, cudaMemcpyDeviceToHost);
    cudaMemcpy(re1.data(), dev_U, sizeof(float) * height * height * batch, cudaMemcpyDeviceToHost);
    cudaMemcpy(re2.data(), dev_V, sizeof(float) * width * width * batch, cudaMemcpyDeviceToHost);

    for(int i=0; i<batch; i++){
        sort(re0.begin() + i*minmn, re0.begin() + (i+1)*minmn, greater<float>());
    }
    print_matrix(re0.data(), batch, minmn, "./io_files/out.txt");
    printf("svd time:%f\n", test_result[1]);
    printf("singular value have been writed into ./io_files/out.txt\n");

    cudaMemset(dev_V, 0, sizeof(float) * width * width * batch);
	cudaMemset(dev_U, 0, sizeof(float) * height * height * batch);
    cudaMemset(dev_diag, 0, sizeof(float) * minmn * batch);


    // cusolver svd
    if(height <= 32 && width <= 32){
        cusolver_svd_batched(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
    }
    else{
       cusolver_svd(dev_A, shape, dev_diag, dev_U, dev_V, test_result);
    }
    
    vector<float> re3(minmn * batch);
    vector<float> re4(height * height * batch);
    vector<float> re5(width * width * batch);
    cudaMemcpy(re3.data(), dev_diag, sizeof(float) * minmn * batch, cudaMemcpyDeviceToHost);
    cudaMemcpy(re4.data(), dev_U, sizeof(float) * height * height * batch, cudaMemcpyDeviceToHost);
    cudaMemcpy(re5.data(), dev_V, sizeof(float) * width * width * batch, cudaMemcpyDeviceToHost);

    print_matrix(re3.data(), batch, minmn, "./io_files/out_lib.txt");
    printf("cuslover svd time:%f\n", test_result[2]);
    printf("singular value have been writed into ./io_files/out_lib.txt\n");

    free(host_A);
    cudaFree(dev_A);
    cudaFree(dev_U);
    cudaFree(dev_V);
    cudaFree(dev_diag);
    cudaDeviceReset();
}

// generate matrix set
void before_test(){
    int h_array[26] = {8, 8, 16, 16, 24, 24, 32, 32, 32, 32, 64, 64, 128, 128, 256, 256, 512, 512, 1024, 1024, 1024, 1024, 32, 32, 16, 16};
    int w_array[26] = {8, 32, 16, 32, 24, 32, 8, 16, 24, 32, 64, 1024, 128, 1024, 256, 1024, 512, 1024, 64, 128, 512, 1024, 256, 512, 256, 512};

    int sq_array[8] = {100, 500, 1000, 2000, 4000, 5000, 8000, 10000};

    for(int i=0; i<26; i++){
        printf("generate matrix %d × %d             \r", h_array[i], w_array[i]);
        fflush(stdout);
        generate_matrix(h_array[i], w_array[i]);
    }

    for(int j=0; j<8; j++){
        printf("generate matrix %d × %d             \r", sq_array[j], sq_array[j]);
        fflush(stdout);
        generate_matrix(sq_array[j], sq_array[j]);
    }
    printf("\n over \n");
}

void before_test2(){
    generate_matrix_plus(512, 512, 11);
    printf("\n over \n");
}

void before_test3(){
    initCUDA();
    printf("over \n");
}

int main(int argc, char* argv[]){
    initCUDA();
    if(argc == 1){
        printf("================== test0 ==================\n");
        test0_cusolver();
    }
    else if(argc == 2){
        int i;
        sscanf(argv[1], "%d", &i);
        if(i == 1){
            printf("================== test1 ==================\n");
            test1();
        }
        if(i == 2){
            printf("================== test2 ==================\n");
            test2();
            system("./test 2 1");
            system("./test 2 2");
            system("./test 2 3");
            system("./test 2 4");
        }
        if(i == 3){
            printf("================== test3 ==================\n");
            test3();
        }
        if(i == 4){
            printf("================== test4 ==================\n");
            test4();
        }
        if(i == 5){
            printf("================== test5 ==================\n");
            test5();
        }
        if(i == 6){
            printf("================== test6 ==================\n");
            test6();
        }
        if(i == 7){
            printf("================== test7 ==================\n");
            test7();
        }
        if(i == 8){
            printf("================== test8 ==================\n");
            test8();
        }
        if(i == 9){
            printf("================== test9 ==================\n");
            test9();
        }
        if(i == 10){
            printf("================== test10 ==================\n");
            test10();
        }
        if(i == 13){
            printf("================== test13 ==================\n");
            test13();
        }
        if(i == 14){
            printf("================== test14 ==================\n");
            test14();
        }
        if(i == 16){
            printf("================== test16 ==================\n");
            test16();
        }
        if(i == 17){
            printf("================== test17 ==================\n");
            test17();
        }
        if(i == 18){
            printf("================== test18 ==================\n");
            test18();            
        }
        if(i == 19){
            printf("================== test19 ==================\n");
            test19();
        }
        if(i == 20){
            printf("================== test20 ==================\n");
            test20();
        }


        if(i == 99){
            printf("================== generate matrix ==================\n");
            before_test();
        }
        if(i == 98){
            printf("================== generate matrix plus==================\n");
            before_test2();
        }
        if(i == 97){
            printf("================== device propertites ==================\n");
            before_test3();
        }
    }
    else if(argc == 3){
        int i, j;
        sscanf(argv[1], "%d", &i);
        sscanf(argv[2], "%d", &j);
        // printf("i:%d,j:%d\n", i, j);
        if(i == 2){
            test2(j);
        }
        if(i == 7){
            test7(j);
        }
    }
    else if(argc == 4){
        int i, j, k;
        sscanf(argv[1], "%d", &i);
        sscanf(argv[2], "%d", &j);
        sscanf(argv[3], "%d", &k);
        // printf("i:%d,j:%d\n", i, j);
        if(i == 11){
            // printf("intput: batch %d,height and width %d\n", j, k);
            oursvd_prof(j, k);
        }
        if(i == 12){
            // printf("intput: batch %d,height and width %d\n", j, k);
            cusovler_prof(j, k);
        }
        if(i == 0){
            test0_ours(j, k);
        }
    }
    return 0;
}