{
  description = "Optional PyTorch kernels for SPD matrix operations (SPD Learn)";
  inputs.kernel-builder.url = "github:huggingface/kernels/v0.19.1";

  outputs =
    { self, kernel-builder }:
    kernel-builder.lib.genKernelFlakeOutputs {
      inherit self;
      path = ./.;
      # Start with one verified CUDA 13 and one CUDA 12 variant; widen once more ops land.
      torchVersions =
        versions:
        builtins.filter (
          v:
          v.system == "x86_64-linux"
          && (
            (v.torchVersion == "2.15" && (v.cudaVersion or "") == "13.2")
            || (v.torchVersion == "2.11" && (v.cudaVersion or "") == "12.8")
          )
        ) versions;
    };
}
