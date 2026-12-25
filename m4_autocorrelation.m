#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static id<MTLDevice> device;
static id<MTLComputePipelineState> pipeline;
static id<MTLCommandQueue> queue;
static char deviceName[256];

// One threadgroup per lag. Each lane directly sums part of R[tau].
// int32 is exact here: each term is +/-1 and N <= 65535.
static const char *shader =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void direct_acf(device const int *s [[buffer(0)]],\n"
    "                       device int *R [[buffer(1)]],\n"
    "                       constant uint &N [[buffer(2)]],\n"
    "                       uint lane [[thread_index_in_threadgroup]],\n"
    "                       uint3 group [[threadgroup_position_in_grid]]) {\n"
    "    uint tau = group.x;\n"
    "    threadgroup int partial[256];\n"
    "    int sum = 0;\n"
    "    for (uint t = lane; t < N; t += 256) {\n"
    "        uint j = t + tau;\n"
    "        if (j >= N) j -= N;\n"
    "        sum += s[t] * s[j];\n"
    "    }\n"
    "    partial[lane] = sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint stride = 128; stride > 0; stride >>= 1) {\n"
    "        if (lane < stride) partial[lane] += partial[lane + stride];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (lane == 0) R[tau] = partial[0];\n"
    "}\n";

static int fail(char *error, size_t capacity, NSString *message) {
    snprintf(error, capacity, "%s", message.UTF8String);
    return -1;
}

int metal_initialize(char *error, size_t capacity) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device)
            return fail(error, capacity,
                        @"No Metal GPU device. Run this in the normal macOS Terminal.");
        snprintf(deviceName, sizeof(deviceName), "%s", device.name.UTF8String);

        NSError *problem = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:
            [NSString stringWithUTF8String:shader] options:nil error:&problem];
        if (!library) return fail(error, capacity,
            problem.localizedDescription ?: @"Metal shader compilation failed.");
        id<MTLFunction> function = [library newFunctionWithName:@"direct_acf"];
        pipeline = [device newComputePipelineStateWithFunction:function error:&problem];
        if (!pipeline) return fail(error, capacity,
            problem.localizedDescription ?: @"Metal pipeline creation failed.");
        if (pipeline.maxTotalThreadsPerThreadgroup < 256)
            return fail(error, capacity, @"This GPU does not support the required threadgroup.");
        queue = [device newCommandQueue];
        if (!queue) return fail(error, capacity, @"Metal command queue creation failed.");
        return 0;
    }
}

const char *metal_device_name(void) { return deviceName; }

int metal_autocorrelation(const int32_t *input, int32_t *output, uint32_t N,
                          char *error, size_t capacity) {
    @autoreleasepool {
        if (!pipeline || N == 0 || N > 65535)
            return fail(error, capacity, @"Initialize Metal first; require 1 <= N <= 65535.");
        size_t bytes = N * sizeof(int32_t);
        id<MTLBuffer> s = [device newBufferWithBytes:input length:bytes
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> R = [device newBufferWithLength:bytes
                                            options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!s || !R || !command || !encoder)
            return fail(error, capacity, @"Metal buffer or encoder creation failed.");

        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:s offset:0 atIndex:0];
        [encoder setBuffer:R offset:0 atIndex:1];
        [encoder setBytes:&N length:sizeof(N) atIndex:2];
        [encoder dispatchThreadgroups:MTLSizeMake(N, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];  // Include actual GPU completion in timing.
        if (command.status != MTLCommandBufferStatusCompleted)
            return fail(error, capacity,
                command.error.localizedDescription ?: @"Metal execution failed.");
        memcpy(output, R.contents, bytes);
        return 0;
    }
}
