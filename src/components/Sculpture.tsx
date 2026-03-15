import React, { useEffect, useRef, useState } from 'react';

// ==========================================
// 1. RAW MATRIX MATH UTILITIES (No Dependencies)
// ==========================================
const Mat4 = {
  create: () => new Float32Array(16),
  perspective: (out: Float32Array, fovy: number, aspect: number, near: number, far: number) => {
    const f = 1.0 / Math.tan(fovy / 2), nf = 1 / (near - far);
    out.fill(0);
    out[0] = f / aspect; out[5] = f; out[10] = (far + near) * nf;
    out[11] = -1; out[14] = (2 * far * near) * nf;
    return out;
  },
  lookAt: (out: Float32Array, eye: number[], center: number[], up: number[]) => {
    let z0 = eye[0]-center[0], z1 = eye[1]-center[1], z2 = eye[2]-center[2];
    let len = 1/Math.hypot(z0,z1,z2); z0*=len; z1*=len; z2*=len;
    let x0 = up[1]*z2 - up[2]*z1, x1 = up[2]*z0 - up[0]*z2, x2 = up[0]*z1 - up[1]*z0;
    len = 1/Math.hypot(x0,x1,x2); x0*=len; x1*=len; x2*=len;
    let y0 = z1*x2 - z2*x1, y1 = z2*x0 - z0*x2, y2 = z0*x1 - z1*x0;
    out[0]=x0; out[1]=y0; out[2]=z0; out[3]=0;
    out[4]=x1; out[5]=y1; out[6]=z1; out[7]=0;
    out[8]=x2; out[9]=y2; out[10]=z2; out[11]=0;
    out[12]=-(x0*eye[0]+x1*eye[1]+x2*eye[2]);
    out[13]=-(y0*eye[0]+y1*eye[1]+y2*eye[2]);
    out[14]=-(z0*eye[0]+z1*eye[1]+z2*eye[2]);
    out[15]=1; return out;
  },
  multiply: (out: Float32Array, a: Float32Array, b: Float32Array) => {
    let a00=a[0], a01=a[1], a02=a[2], a03=a[3];
    let a10=a[4], a11=a[5], a12=a[6], a13=a[7];
    let a20=a[8], a21=a[9], a22=a[10], a23=a[11];
    let a30=a[12], a31=a[13], a32=a[14], a33=a[15];
    let b0=b[0], b1=b[1], b2=b[2], b3=b[3];
    out[0] = b0*a00 + b1*a10 + b2*a20 + b3*a30;
    out[1] = b0*a01 + b1*a11 + b2*a21 + b3*a31;
    out[2] = b0*a02 + b1*a12 + b2*a22 + b3*a32;
    out[3] = b0*a03 + b1*a13 + b2*a23 + b3*a33;
    b0=b[4]; b1=b[5]; b2=b[6]; b3=b[7];
    out[4] = b0*a00 + b1*a10 + b2*a20 + b3*a30;
    out[5] = b0*a01 + b1*a11 + b2*a21 + b3*a31;
    out[6] = b0*a02 + b1*a12 + b2*a22 + b3*a32;
    out[7] = b0*a03 + b1*a13 + b2*a23 + b3*a33;
    b0=b[8]; b1=b[9]; b2=b[10]; b3=b[11];
    out[8] = b0*a00 + b1*a10 + b2*a20 + b3*a30;
    out[9] = b0*a01 + b1*a11 + b2*a21 + b3*a31;
    out[10] = b0*a02 + b1*a12 + b2*a22 + b3*a32;
    out[11] = b0*a03 + b1*a13 + b2*a23 + b3*a33;
    b0=b[12]; b1=b[13]; b2=b[14]; b3=b[15];
    out[12] = b0*a00 + b1*a10 + b2*a20 + b3*a30;
    out[13] = b0*a01 + b1*a11 + b2*a21 + b3*a31;
    out[14] = b0*a02 + b1*a12 + b2*a22 + b3*a32;
    out[15] = b0*a03 + b1*a13 + b2*a23 + b3*a33;
    return out;
  }
};

// ==========================================
// 2. WGSL SHADERS (COMPUTE + RENDER)
// ==========================================
const computeShaderWGSL = `
struct Params {
    time: f32,
    delay: f32,
    wave_amplitude: f32,
    decoherence: f32,
    resolution: vec2<f32>,
    frame_idx: f32,
    pad: f32,
}

struct Particle {
    position: vec4<f32>,
    color: vec4<f32>,
}

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var history: texture_2d_array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let x = global_id.x;
    let y = global_id.y;
    let resX = u32(params.resolution.x);
    let resY = u32(params.resolution.y);
    
    if (x >= resX || y >= resY) { return; }

    let idx = y * resX + x;
    let uv = vec2<f32>(f32(x) / params.resolution.x, f32(y) / params.resolution.y);

    let hist_depth = 60u;
    let current_z = u32(params.frame_idx) % hist_depth;
    let delayed_z = (u32(params.frame_idx) + hist_depth - u32(params.delay)) % hist_depth;

    // Tensor network read (Time-Travel)
    // We flip X to act as a mirror
    let mirror_x = i32(resX - x - 1u);
    let live_col = textureLoad(history, vec2<i32>(mirror_x, i32(y)), i32(current_z), 0);
    let past_col = textureLoad(history, vec2<i32>(mirror_x, i32(y)), i32(delayed_z), 0);

    // Calculate perceptual luminance diff
    let lum_live = dot(live_col.rgb, vec3<f32>(0.299, 0.587, 0.114));
    let lum_past = dot(past_col.rgb, vec3<f32>(0.299, 0.587, 0.114));
    let diff = abs(lum_live - lum_past);

    // Quantum Wave Function (Schrödinger Interference Pattern)
    let cx = uv.x - 0.5;
    let cy = uv.y - 0.5;
    let r = sqrt(cx*cx + cy*cy);
    let theta = atan2(cy, cx);
    let wave = sin(r * 40.0 - params.time * 3.0) * cos(theta * 12.0) * params.wave_amplitude;

    // Extrusion Manifold
    let target_z = (diff * params.decoherence) + wave;

    // Smooth physics (Hooke's Law relaxation)
    var pos = particles[idx].position;
    pos.z = mix(pos.z, target_z, 0.15);

    // Base layout coordinates
    pos.x = (uv.x - 0.5) * 6.0;
    pos.y = -(uv.y - 0.5) * 6.0; // Invert Y for 3D world space
    pos.w = 1.0;

    particles[idx].position = pos;

    // Data-driven coloring
    let energy = vec3<f32>(diff * 1.5, wave * 0.5, 1.0 - diff);
    let final_color = mix(live_col.rgb, energy, clamp(params.wave_amplitude * 0.5 + diff, 0.0, 1.0));
    particles[idx].color = vec4<f32>(final_color, 1.0);
}
`;

const renderShaderWGSL = `
struct Particle {
    position: vec4<f32>,
    color: vec4<f32>,
}

struct Camera {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<storage, read> particles: array<Particle>;
@group(0) @binding(1) var<uniform> camera: Camera;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(instance_index) idx: u32, @builtin(vertex_index) v_idx: u32) -> VertexOutput {
    // We draw an instanced quad for each particle
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-0.5, -0.5), vec2<f32>(0.5, -0.5), vec2<f32>(-0.5, 0.5),
        vec2<f32>(-0.5, 0.5),  vec2<f32>(0.5, -0.5), vec2<f32>(0.5, 0.5)
    );
    
    let p = particles[idx];
    
    // Size scales with the Z depth (diff) to emphasize movement
    let base_size = 0.02;
    let size_multiplier = base_size + abs(p.position.z) * 0.015;
    let offset = quad[v_idx] * size_multiplier;
    
    var world_pos = p.position.xyz;
    world_pos.x += offset.x;
    world_pos.y += offset.y;

    var out: VertexOutput;
    out.position = camera.view_proj * vec4<f32>(world_pos, 1.0);
    out.color = p.color;
    out.uv = quad[v_idx] + 0.5;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Shape it into a circle
    let dist = distance(in.uv, vec2<f32>(0.5, 0.5));
    if (dist > 0.5) { discard; }
    
    return in.color;
}
`;

interface SculptureProps {
  delay: number;
  decoherence: number;
  waveAmplitude: number;
  orbitAngle: number;
  onFpsUpdate: (fps: string) => void;
}

export default function Sculpture({
  delay,
  decoherence,
  waveAmplitude,
  orbitAngle,
  onFpsUpdate
}: SculptureProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [error, setError] = useState<string | null>(null);
  
  const propsRef = useRef({ delay, decoherence, waveAmplitude, orbitAngle });
  useEffect(() => {
    propsRef.current = { delay, decoherence, waveAmplitude, orbitAngle };
  }, [delay, decoherence, waveAmplitude, orbitAngle]);

  useEffect(() => {
    let animationFrameId: number;
    let isRunning = true;

    async function init() {
      if (!navigator.gpu) {
        setError('WebGPU is not supported in this browser. Please use Chrome 113+, Edge 113+, or Safari 18+.');
        return;
      }

      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) {
        setError('Failed to get WebGPU adapter.');
        return;
      }
      const device = await adapter.requestDevice();
      
      const canvas = canvasRef.current;
      if (!canvas) return;
      const context = canvas.getContext('webgpu');
      if (!context) {
        setError('Failed to get WebGPU context.');
        return;
      }
      const presentationFormat = navigator.gpu.getPreferredCanvasFormat();
      
      context.configure({ device, format: presentationFormat, alphaMode: 'premultiplied' });

      // Video Stream Setup
      const video = document.createElement('video');
      video.autoplay = true; 
      video.muted = true; 
      video.playsInline = true;
      try {
          video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 512, height: 512 } });
          await video.play();
      } catch (e) {
          console.warn("Camera blocked! The system will attempt to run on a simulated proxy feed.");
          // Fallback to a synthetic feed if camera is blocked
          // In a real scenario, we'd draw some animated patterns to the texCanvas
      }

      // Proxy canvas to conform video into perfect 512x512 for the Compute Shader
      const texCanvas = document.createElement('canvas');
      texCanvas.width = 512; 
      texCanvas.height = 512;
      const texCtx = texCanvas.getContext('2d');
      if (!texCtx) return;

      // System Parameters
      const GRID_SIZE = 512;
      const PARTICLE_COUNT = GRID_SIZE * GRID_SIZE; // 262,144 particles
      const HISTORY_DEPTH = 60; // 60 frames of temporal memory

      // --- WebGPU Buffers & Textures ---
      // 1. History Tensor (3D Texture)
      const historyTexture = device.createTexture({
          size:[GRID_SIZE, GRID_SIZE, HISTORY_DEPTH],
          dimension: '2d',
          format: 'rgba8unorm',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT
      });

      // 2. Particle Storage Buffer (Pos[4] + Color[4] = 8 floats = 32 bytes per particle)
      const particleBuffer = device.createBuffer({
          size: PARTICLE_COUNT * 32,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX,
      });

      // 3. Uniform Buffer for Compute Shader
      const computeUniforms = new Float32Array(8); // time, delay, wave_amp, dec, resX, resY, frame_idx, pad
      const computeUniformBuffer = device.createBuffer({
          size: computeUniforms.byteLength,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      });

      // 4. Uniform Buffer for Render Shader (Camera Matrix)
      const cameraBuffer = device.createBuffer({
          size: 64, // 4x4 matrix = 16 floats * 4 bytes = 64
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      });

      // --- Pipelines ---
      // Compute Pipeline
      const computeModule = device.createShaderModule({ code: computeShaderWGSL });
      const computePipeline = device.createComputePipeline({
          layout: 'auto',
          compute: { module: computeModule, entryPoint: 'main' }
      });

      const computeBindGroup = device.createBindGroup({
          layout: computePipeline.getBindGroupLayout(0),
          entries:[
              { binding: 0, resource: { buffer: particleBuffer } },
              { binding: 1, resource: historyTexture.createView({ dimension: '2d-array' }) },
              { binding: 2, resource: { buffer: computeUniformBuffer } }
          ]
      });

      // Render Pipeline
      const renderModule = device.createShaderModule({ code: renderShaderWGSL });
      const renderPipeline = device.createRenderPipeline({
          layout: 'auto',
          vertex: { module: renderModule, entryPoint: 'vs_main' },
          fragment: { module: renderModule, entryPoint: 'fs_main', targets:[{ format: presentationFormat }] },
          primitive: { topology: 'triangle-list' },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' }
      });

      const renderBindGroup = device.createBindGroup({
          layout: renderPipeline.getBindGroupLayout(0),
          entries:[
              { binding: 0, resource: { buffer: particleBuffer } },
              { binding: 1, resource: { buffer: cameraBuffer } }
          ]
      });

      let depthTexture = device.createTexture({
          size: [canvas.width, canvas.height],
          format: 'depth24plus',
          usage: GPUTextureUsage.RENDER_ATTACHMENT
      });

      // Matrices
      const projMatrix = Mat4.create();
      const viewMatrix = Mat4.create();
      const viewProjMatrix = Mat4.create();

      // Resize Handler
      function resize() {
          if (!canvas) return;
          // Use a smaller pixel ratio for performance if needed, but devicePixelRatio is sharper
          const dpr = window.devicePixelRatio || 1;
          canvas.width = window.innerWidth * dpr;
          canvas.height = window.innerHeight * dpr;
          Mat4.perspective(projMatrix, Math.PI / 4, canvas.width / canvas.height, 0.1, 100.0);
      }
      window.addEventListener('resize', resize);
      resize(); // Initial calculation

      // --- Main Render Loop ---
      let frameIndex = 0;
      let startTime = performance.now();
      let lastTime = startTime;

      async function frame() {
          if (!isRunning) return;
          
          const now = performance.now();
          const t = (now - startTime) / 1000.0;
          const dt = now - lastTime;
          lastTime = now;
          
          if(frameIndex % 10 === 0) onFpsUpdate(dt.toFixed(1) + ' ms');

          // 1. Capture Video to Texture
          if (video.readyState >= video.HAVE_CURRENT_DATA) {
              // Draw video to square proxy canvas (centers and crops)
              const side = Math.min(video.videoWidth, video.videoHeight);
              const sx = (video.videoWidth - side) / 2;
              const sy = (video.videoHeight - side) / 2;
              texCtx!.drawImage(video, sx, sy, side, side, 0, 0, GRID_SIZE, GRID_SIZE);

              // Copy to GPU Tensor Array at the current depth slice
              const targetZ = frameIndex % HISTORY_DEPTH;
              device.queue.copyExternalImageToTexture(
                  { source: texCanvas },
                  { texture: historyTexture, origin:[0, 0, targetZ] },
                  [GRID_SIZE, GRID_SIZE, 1]
              );
          } else if (!video.srcObject) {
              // Synthetic feed if no camera
              texCtx!.fillStyle = `hsl(${(t * 50) % 360}, 50%, 50%)`;
              texCtx!.fillRect(0, 0, GRID_SIZE, GRID_SIZE);
              texCtx!.fillStyle = 'white';
              texCtx!.beginPath();
              texCtx!.arc(GRID_SIZE/2 + Math.sin(t*2)*100, GRID_SIZE/2 + Math.cos(t*2)*100, 50, 0, Math.PI*2);
              texCtx!.fill();

              const targetZ = frameIndex % HISTORY_DEPTH;
              device.queue.copyExternalImageToTexture(
                  { source: texCanvas },
                  { texture: historyTexture, origin:[0, 0, targetZ] },
                  [GRID_SIZE, GRID_SIZE, 1]
              );
          }

          // 2. Update Compute Uniforms
          computeUniforms[0] = t;
          computeUniforms[1] = propsRef.current.delay;
          computeUniforms[2] = propsRef.current.waveAmplitude;
          computeUniforms[3] = propsRef.current.decoherence;
          computeUniforms[4] = GRID_SIZE;
          computeUniforms[5] = GRID_SIZE;
          computeUniforms[6] = frameIndex;
          device.queue.writeBuffer(computeUniformBuffer, 0, computeUniforms);

          // 3. Update Camera Matrix
          const angle = propsRef.current.orbitAngle;
          const radius = 6.0;
          const eye =[Math.sin(angle)*radius, 0, Math.cos(angle)*radius];
          Mat4.lookAt(viewMatrix, eye, [0, 0, 0], [0, 1, 0]);
          Mat4.multiply(viewProjMatrix, projMatrix, viewMatrix);
          device.queue.writeBuffer(cameraBuffer, 0, viewProjMatrix);

          // 4. Dispatch Commands
          const commandEncoder = device.createCommandEncoder();

          // Pass 1: Compute Tensor Manifold
          const computePass = commandEncoder.beginComputePass();
          computePass.setPipeline(computePipeline);
          computePass.setBindGroup(0, computeBindGroup);
          // Dispatch workgroups (512 / 16 = 32. 32x32 = 1024 workgroups)
          computePass.dispatchWorkgroups(Math.ceil(GRID_SIZE / 16), Math.ceil(GRID_SIZE / 16));
          computePass.end();

          // Pass 2: Render Particle Mesh
          const renderPassDescriptor: GPURenderPassDescriptor = {
              colorAttachments:[{
                  view: context.getCurrentTexture().createView(),
                  clearValue: { r: 0.02, g: 0.03, b: 0.04, a: 1.0 },
                  loadOp: 'clear',
                  storeOp: 'store'
              }],
              depthStencilAttachment: {
                  view: depthTexture.createView(),
                  depthClearValue: 1.0,
                  depthLoadOp: 'clear',
                  depthStoreOp: 'store',
              }
          };

          // Resize depth texture dynamically if window changes
          if(depthTexture.width !== canvas!.width || depthTexture.height !== canvas!.height) {
              depthTexture.destroy();
              depthTexture = device.createTexture({
                  size: [canvas!.width, canvas!.height], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT
              });
              renderPassDescriptor.depthStencilAttachment!.view = depthTexture.createView();
          }

          const renderPass = commandEncoder.beginRenderPass(renderPassDescriptor);
          renderPass.setPipeline(renderPipeline);
          renderPass.setBindGroup(0, renderBindGroup);
          // Draw 6 vertices per instance (1 quad), for PARTICLE_COUNT instances
          renderPass.draw(6, PARTICLE_COUNT, 0, 0);
          renderPass.end();

          device.queue.submit([commandEncoder.finish()]);

          frameIndex++;
          animationFrameId = requestAnimationFrame(frame);
      }

      // Start loop
      animationFrameId = requestAnimationFrame(frame);

      // Cleanup function
      return () => {
        isRunning = false;
        window.removeEventListener('resize', resize);
        cancelAnimationFrame(animationFrameId);
        // Destroy WebGPU resources
        historyTexture.destroy();
        particleBuffer.destroy();
        computeUniformBuffer.destroy();
        cameraBuffer.destroy();
        depthTexture.destroy();
        device.destroy();
        if (video.srcObject) {
          (video.srcObject as MediaStream).getTracks().forEach(track => track.stop());
        }
      };
    }

    let cleanupFn: (() => void) | undefined;
    init().then(cleanup => {
      if (cleanup) cleanupFn = cleanup;
    });

    return () => {
      isRunning = false;
      if (cleanupFn) cleanupFn();
    };
  }, []); // Run once on mount

  if (error) {
    return (
      <div className="flex items-center justify-center w-full h-full bg-black text-red-500 p-8 text-center border border-red-500/30 bg-red-500/10">
        {error}
      </div>
    );
  }

  return (
    <canvas 
      ref={canvasRef} 
      className="block w-full h-full"
      style={{ width: '100%', height: '100%' }}
    />
  );
}
