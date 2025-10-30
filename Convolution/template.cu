#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <wb.h>
#include <math.h>
#include <assert.h>
#include <stdio.h>

// Global Variables (From template): 
#define MASK_WIDTH 5
#define O_TILE_WIDTH 16
#define clamp(x) (fminf(fmaxf((x), 0.0F), 1.0F))	// CHANGED 0.0 -> 0.0f and 1.0 to 1.0f

// Global Variables (I added):
#define MASK_RADIUS (MASK_WIDTH / 2)		// MASK_WIDTH is diameter
#define BLOCK_WIDTH (O_TILE_WIDTH + MASK_WIDTH - 1)		// starts at 0, so -1

//-use the constant memory for the convolution mask
__constant__ float deviceMask[MASK_WIDTH * MASK_WIDTH];

//implement the tiled 2D convolution kernel with adjustments for channels and make sure to:
//-clamp your output values
__global__ void convolution2D(
	const float* __restrict__ I,
	float* O,
	int width, int height, int channels) {

	//-use shared memory to reduce the number of global accesses and handle the boundary conditions when loading input list elements into the shared memory
	__shared__ float N_s[BLOCK_WIDTH][BLOCK_WIDTH][3];

	// initialize variables
	int tx = threadIdx.x;		// thread index: X (within block)
	int ty = threadIdx.y;		// thread index: Y (within block)
	int block_x = blockIdx.x;	// block index: X
	int block_y = blockIdx.y;	// block index: Y

	// Thread (tx, ty) output pixel coordinates: 
	int row_o = block_y * O_TILE_WIDTH;	// Block Index Y * Width
	row_o += ty;							// shift offset of the blocks position by ty
	int col_o = block_x * O_TILE_WIDTH;	// Block Index X * Width
	col_o += tx;							// shift offset of the blocks position by tx

	int row_i = row_o - MASK_RADIUS;		// current posiiton ROW
	int col_i = col_o - MASK_RADIUS;		// current position COL

	// Load the shared memory tile
	// Each thread will load one pixel per channel
	for (int ch = 0; ch < channels; ch++) {		// parse through num of channels
		// keep within bounds
		if ((row_i >= 0) && (row_i < height) && (col_i >= 0) && (col_i < width)) {
			// calculate the pixel to load
			int inputIndex = (row_i * width + col_i) * channels + ch;
			N_s[ty][tx][ch] = I[inputIndex];
		}
		else {
			N_s[ty][tx][ch] = 0.0f;		// zero padding for out of bounds/ edges
		}
	}
	__syncthreads();

	// ensure the computation is for only the valid region within the tile
	if (ty < O_TILE_WIDTH && tx < O_TILE_WIDTH && row_o < height && col_o < width) {
		for (int ch = 0; ch < channels; ch++) {
			float acc = 0.0f;
			// mask the iteration over the 5x5 window:
			for (int y = 0; y < MASK_WIDTH; ++y) {
				for (int x = 0; x < MASK_WIDTH; ++x) {
					// N_s is being offset by thread local pos + mask index
					float imgVal = N_s[ty + y][tx + x][ch];
					float maskVal = deviceMask[y * MASK_WIDTH + x];
					acc += imgVal * maskVal; 
				}
			}
			int outIndex = (row_o * width + col_o) * channels + ch;
			O[outIndex] = clamp(acc);
		}
	}
}


int main(int argc, char *argv[]) {
  wbArg_t arg;
  int maskRows;
  int maskColumns;
  int imageChannels;
  int imageWidth;
  int imageHeight;
  char *inputImageFile;
  char *inputMaskFile;
  wbImage_t inputImage;
  wbImage_t outputImage;
  float *hostInputImageData;
  float *hostOutputImageData;
  float *hostMaskData;
  float *deviceInputImageData;
  float *deviceOutputImageData;
  // float *deviceMaskData;		// compiler says it's never used and gives warning

  arg = wbArg_read(argc, argv); /* parse the input arguments */

  inputImageFile = wbArg_getInputFile(arg, 0);
  inputMaskFile  = wbArg_getInputFile(arg, 1);

  inputImage   = wbImport(inputImageFile);
  hostMaskData = (float *)wbImport(inputMaskFile, &maskRows, &maskColumns);

  assert(maskRows == MASK_WIDTH);    /* mask height is fixed to 5 */
  assert(maskColumns == MASK_WIDTH); /* mask width is fixed to 5 */

  imageWidth    = wbImage_getWidth(inputImage);
  imageHeight   = wbImage_getHeight(inputImage);
  imageChannels = wbImage_getChannels(inputImage);

  outputImage = wbImage_new(imageWidth, imageHeight, imageChannels);

  hostInputImageData  = wbImage_getData(inputImage);
  hostOutputImageData = wbImage_getData(outputImage);

  size_t imageSizeBytes = (size_t)imageWidth * imageHeight * imageChannels * sizeof(float);

  wbTime_start(GPU, "Doing GPU Computation (memory + compute)");

  wbTime_start(GPU, "Doing GPU memory allocation");
  //allocate device memory
  cudaMalloc((void**)&deviceInputImageData, imageSizeBytes);
  cudaMalloc((void**)&deviceOutputImageData, imageSizeBytes);
  wbTime_stop(GPU, "Doing GPU memory allocation");

  wbTime_start(Copy, "Copying data to the GPU");
  //copy host memory to device
  cudaMemcpy(deviceInputImageData, hostInputImageData, imageSizeBytes, cudaMemcpyHostToDevice);
  cudaMemcpyToSymbol(deviceMask, hostMaskData, MASK_WIDTH * MASK_WIDTH * sizeof(float));
  wbTime_stop(Copy, "Copying data to the GPU");

  wbTime_start(Compute, "Doing the computation on the GPU");
  //initialize thread block and kernel grid dimensions
  dim3 blockDim(BLOCK_WIDTH, BLOCK_WIDTH, 1); // BLOCK_WIDTH x BLOCK_WIDTH threads to fill shared tile
  dim3 gridDim((imageWidth + O_TILE_WIDTH - 1) / O_TILE_WIDTH,
	  (imageHeight + O_TILE_WIDTH - 1) / O_TILE_WIDTH,
	  1);
  //invoke CUDA kernel	
  convolution2D <<<gridDim, blockDim >>> (deviceInputImageData,
	  deviceOutputImageData,
	  imageWidth, imageHeight, imageChannels);
  wbTime_stop(Compute, "Doing the computation on the GPU");

  wbTime_start(Copy, "Copying data from the GPU");
  //copy results from device to host	
  cudaMemcpy(hostOutputImageData, deviceOutputImageData, imageSizeBytes, cudaMemcpyDeviceToHost);
  wbTime_stop(Copy, "Copying data from the GPU");

  wbTime_stop(GPU, "Doing GPU Computation (memory + compute)");

  wbSolution(arg, outputImage);

  //deallocate device memory	
  if (deviceInputImageData)  cudaFree(deviceInputImageData);
  if (deviceOutputImageData) cudaFree(deviceOutputImageData);

  free(hostMaskData);
  wbImage_delete(outputImage);
  wbImage_delete(inputImage);

  return 0;
}
