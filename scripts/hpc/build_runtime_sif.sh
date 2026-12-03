#!/usr/bin/env bash
# Build on an allocated Ubuntu amd64 node. Python/CUDA packages come from the
# shared agent Conda environment and the GPU driver comes from Apptainer --nv.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit the image build through Slurm}"
output=${1:?Pass an absolute path for the new SIF}
[[ "$output" = /* && ! -e "$output" ]]
staging=$(mktemp -d)
trap 'rm -rf -- "$staging"' EXIT
root=$staging/root
mkdir -p "$root"/{usr/bin,usr/sbin,usr/lib/x86_64-linux-gnu,usr/lib64,etc/ssl/certs,home,dev,proc,sys,run,tmp,var/tmp,mnt}
for directory in bin sbin lib lib64; do ln -s "usr/$directory" "$root/$directory"; done
cp /usr/bin/busybox "$root/usr/bin/"
while read -r app; do ln -sf busybox "$root/usr/bin/$app"; done < <(busybox --list)
# Copy the local distribution's public runtime binaries and their linked libraries.
binaries=(/bin/bash /bin/dash /bin/sox /usr/sbin/ldconfig.real)
libraries=(/lib/x86_64-linux-gnu/lib{c,m,mvec,dl,pthread,rt,resolv,nss_dns,nss_files,util}.so.*
 /lib/x86_64-linux-gnu/lib{stdc++,gcc_s,gomp,numa,sndfile,sox,expat,z,ffi,uuid}.so.*
 /lib/x86_64-linux-gnu/sox/*.so)
for src in "${binaries[@]}" "${libraries[@]}"; do
    [[ -f "$src" ]] || continue
    mkdir -p "$root$(dirname "$src")"
    cp --remove-destination -L "$src" "$root$src"
done
ldd "${binaries[@]}" "${libraries[@]}" 2>/dev/null | awk '/=> \/|^\s*\// {for(i=1;i<=NF;i++) if ($i ~ /^\// && $i !~ /:$/) print $i}' | sort -u > "$staging/deps"
while read -r src; do mkdir -p "$root$(dirname "$src")"; cp -L "$src" "$root$src"; done < "$staging/deps"
cp -L /lib64/ld-linux-x86-64.so.2 "$root/usr/lib64/"
ln -sf ldconfig.real "$root/usr/sbin/ldconfig"
ln -sf libsndfile.so.1 "$root/usr/lib/x86_64-linux-gnu/libsndfile.so"
mkdir -p "$root/usr/lib/locale"
cp -r /usr/lib/locale/C.utf8 "$root/usr/lib/locale/"
ln -sf dash "$root/usr/bin/sh"
cp -L /etc/os-release /etc/nsswitch.conf "$root/etc/"
cp /etc/ssl/certs/ca-certificates.crt "$root/etc/ssl/certs/"
echo 'root:x:0:0:root:/root:/bin/bash' > "$root/etc/passwd"
echo 'root:x:0:' > "$root/etc/group"
chmod 1777 "$root/tmp" "$root/var/tmp"
apptainer build --disable-cache "$staging/runtime.sif" "$root"
apptainer exec "$staging/runtime.sif" /bin/bash -ec 'command -v sox && sox --version'
apptainer exec "$staging/runtime.sif" /home/lixh26/miniconda3/envs/agent/bin/python -c 'import soundfile, torchaudio; assert "soundfile" in torchaudio.list_audio_backends()'
cp "$staging/runtime.sif" "$output"
sha256sum "$output"
