FROM gcr.io/distroless/cc-debian13:debug-nonroot@sha256:ffd90582d6836cd1b2b247efc432fdb8154a1a14e50c4e725e6e18cd220e00d9
LABEL org.opencontainers.image.source="https://github.com/abatilo/blink"
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu
COPY --chmod=0444 model/LICENSE model/NOTICE /licenses/qwen4/
COPY --chmod=0444 target/release/blink.cubin /blink.cubin
COPY --chmod=0555 target/release/blink /blink
USER 65532:65532
ENTRYPOINT ["/blink"]
CMD ["--version"]
