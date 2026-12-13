set -euo pipefail

toolkit=$(mktemp -d)
trap 'rm -rf "$toolkit"' EXIT

fetch_component() {
    local component=$1
    local version=$2
    local checksum=$3
    local archive="$component-linux-x86_64-$version-archive.tar.xz"
    local url="https://developer.download.nvidia.com/compute/cuda/redist/$component/linux-x86_64/$archive"
    curl --proto '=https' --fail --silent --show-error --location --retry 3 "$url" -o "$toolkit/$archive"
    printf '%s  %s\n' "$checksum" "$toolkit/$archive" | sha256sum --check -
    tar -xf "$toolkit/$archive" --strip-components=1 -C "$toolkit"
}

fetch_component cuda_nvcc 12.9.86 7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35
fetch_component cuda_cudart 12.9.79 1f6ad42d4f530b24bfa35894ccf6b7209d2354f59101fd62ec4a6192a184ce99
fetch_component cuda_cccl 12.9.27 8b1a5095669e94f2f9afd7715533314d418179e9452be61e2fde4c82a3e542aa

mkdir -p target/release
"$toolkit/bin/nvcc" -std=c++17 -O3 -arch=sm_120a --cubin cuda/blink.cu -o target/release/blink.cubin
