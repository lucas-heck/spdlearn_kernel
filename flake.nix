  {
    description = "Optional PyTorch kernels for SPD matrix operations (SPD Learn)";
    inputs.kernel-builder.url = "github:huggingface/kernels";

    outputs =
      { self, kernel-builder }:
      kernel-builder.lib.genKernelFlakeOutputs {
        inherit self;
        path = ./.;
        torchVersions =
          versions: builtins.filter (v: v.system == "x86_64-linux" && (v ? cudaVersion))
          versions;
      };
  }
