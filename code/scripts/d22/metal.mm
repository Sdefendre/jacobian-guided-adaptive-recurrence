// Synchronous Apple GPU bridge. All allocation and compilation precede timing.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../d20/columns.hpp"
#include <cstring>

struct Params {
    uint32_t n, mode, seed, tracing, write[3];
    float beta, weight[5], noise[2];
};
struct Result { uint32_t tick, columns, extra, error; float drift, spread; };
static_assert(sizeof(Params)==60 && sizeof(Result)==24);

struct Context {
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> buffers[6];
    uint32_t maxCells, maxCount;
    uint32_t owners;
};

static int fail(char *msg, NSString *reason) {
    snprintf(msg,1024,"%s",reason.UTF8String ?: "Metal error");
    return -1;
}

extern "C" void releaseContext(Context *ctx) { delete ctx; }

extern "C" Context *makeContext(const char *src, uint32_t cells,
                                 uint32_t count, uint32_t owners, char *msg) {
    @autoreleasepool {
        id<MTLDevice> device=MTLCreateSystemDefaultDevice();
        if (!device) { fail(msg,@"Metal device unavailable"); return nullptr; }
        NSError *err=nil;
        MTLCompileOptions *options=[MTLCompileOptions new];
        options.mathMode=MTLMathModeSafe;
        id<MTLLibrary> lib=[device newLibraryWithSource:[NSString stringWithUTF8String:src]
                                               options:options error:&err];
        if (!lib) { fail(msg,err.localizedDescription); return nullptr; }
        id<MTLFunction> fn=[lib newFunctionWithName:owners ? @"compact" : @"simulate"];
        id<MTLComputePipelineState> pipeline=[device newComputePipelineStateWithFunction:fn error:&err];
        if (!pipeline) { fail(msg,err.localizedDescription); return nullptr; }
        Context *ctx=new Context{};
        ctx->owners=owners;
        ctx->pipeline=pipeline;
        ctx->queue=[device newCommandQueue];
        ctx->maxCells=cells;
        ctx->maxCount=count;
        NSUInteger bytes[]={cells,1024*5*sizeof(float),owners ? 4ul : cells*44ul,cells*sizeof(int),
                            count*sizeof(Result),count*19*4*sizeof(float)};
        for (int i=0;i<6;++i) {
            ctx->buffers[i]=[device newBufferWithLength:bytes[i] options:MTLResourceStorageModeShared];
            if (!ctx->buffers[i] || !ctx->queue) {
                fail(msg,@"Metal resources unavailable"); delete ctx; return nullptr;
            }
        }
        snprintf(msg,1024,"%s",device.name.UTF8String);
        return ctx;
    }
}

extern "C" int launch(Context *ctx, const uint8_t *x, uint32_t count, Params *params,
                      const double *scores, const double *bearing, double temp,
                      int32_t *marks, Result *result, float *trace, double *duration, char *msg) {
    @autoreleasepool {
        if (!ctx || !count || count>ctx->maxCount || params->n<3 || params->n>1024 ||
            (params->tracing && !trace)) return fail(msg,@"Invalid Metal launch");
        const size_t cells=size_t(params->n)*params->n*count;
        if (cells>ctx->maxCells) return fail(msg,@"Batch exceeds allocation");
        auto &buf=ctx->buffers;
        memcpy(buf[0].contents,x,cells);
        const auto table=kernel(scores,bearing,temp);
        auto data=static_cast<float *>(buf[1].contents);
        for (const auto &col : table) for (double p : col) *data++=float(p);
        id<MTLCommandBuffer> cmd=[ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder=[cmd computeCommandEncoder];
        if (!encoder) return fail(msg,@"Metal encoder unavailable");
        [encoder setComputePipelineState:ctx->pipeline];
        for (int i=0;i<6;++i) [encoder setBuffer:buf[i] offset:0 atIndex:i];
        [encoder setBytes:params length:sizeof(Params) atIndex:6];
        [encoder dispatchThreads:MTLSizeMake(count,1,1)
           threadsPerThreadgroup:MTLSizeMake(ctx->owners ? ctx->owners : ctx->pipeline.threadExecutionWidth,1,1)];
        [encoder endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted) return fail(msg,cmd.error.localizedDescription);
        *duration=cmd.GPUEndTime-cmd.GPUStartTime;
        memcpy(marks,buf[3].contents,cells*sizeof(int32_t));
        memcpy(result,buf[4].contents,count*sizeof(Result));
        if (params->tracing) memcpy(trace,buf[5].contents,count*19*4*sizeof(float));
        return 0;
    }
}
