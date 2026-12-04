import React, { memo, useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { loadAvatar, relaxArms, applySpeakingArms, framePortrait, portraitFov, type AvatarRig, type AvatarSource } from "./avatarRig";
import { IdleBehavior } from "./idleBehavior";
import { VrmaPlayer } from "./vrmaPlayer";
import { GazeTarget } from "../types";
import type { MouthFrame } from "../audio/lipSyncEngine";
import type { TurnPerformance } from "../audio/turnPerformance";
import { MicroActing } from "./microActing";

interface VrmStageProps {
  gazeRef: React.MutableRefObject<GazeTarget>;
  readInteraction: () => { tick: number; active: boolean; mouth: number | MouthFrame; renderMouth?: MouthFrame; mode?: "private" | "public" };
  performanceTrack: TurnPerformance;
  source: AvatarSource | null;
  subtitle: string;
  subtitleScope: number;
  waitingForSpeech: boolean;
}

// Keeping the outgoing line allows a real opacity transition. App remounts
// this component on a privacy boundary, which also removes any outgoing DOM.
function StageSubtitle({ text, waiting }: { text: string; waiting: boolean }) {
  const nextId = useRef(1);
  const [lines, setLines] = useState(() => ({
    current: text, currentId: 0, waiting, previous: "", previousId: -1, previousWaiting: false,
  }));
  useEffect(() => {
    setLines((old) => {
      if (text === old.current && waiting === old.waiting) return old;
      if (text === old.current) return { ...old, waiting };
      const outgoing = old.current || old.previous;
      const outgoingId = old.current ? old.currentId : old.previousId;
      return {
        current: text,
        currentId: nextId.current++,
        waiting,
        previous: outgoing === text ? "" : outgoing,
        previousId: outgoing === text ? -1 : outgoingId,
        previousWaiting: old.current ? old.waiting : old.previousWaiting,
      };
    });
  }, [text, waiting]);
  useEffect(() => {
    if (!lines.previous) return;
    const timer = window.setTimeout(() => setLines(old => ({ ...old, previous: "", previousId: -1 })), 170);
    return () => window.clearTimeout(timer);
  }, [lines.currentId, lines.previousId, lines.previous]);

  const line = (key: number, value: string, isWaiting: boolean, leaving: boolean) => value && (
    <div key={key} className="subtitle-bar" data-waiting={isWaiting} data-leaving={leaving}
      role={leaving ? undefined : "status"} aria-live={leaving ? undefined : "polite"}
      aria-hidden={leaving || undefined} aria-atomic="true">{value}</div>
  );
  return <>{[line(lines.currentId, lines.current, lines.waiting, false), line(lines.previousId, lines.previous, lines.previousWaiting, true)]}</>;
}

const VrmStageImpl: React.FC<VrmStageProps> = ({
  gazeRef,
  readInteraction,
  performanceTrack,
  source, subtitle, subtitleScope, waitingForSpeech,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [statusText, setStatusText] = useState<string>("正在加载 3D 角色...");

  useEffect(() => {
    const container = containerRef.current;
    if (!container || !source) return;

    const scene = new THREE.Scene();
    const isVrm = source.format === "vrm";
    let contextLost = false;

    const camera = new THREE.PerspectiveCamera(
      portraitFov,
      container.clientHeight > 0 ? container.clientWidth / container.clientHeight : 16 / 9,
      0.1,
      20
    );
    camera.position.set(0, 1.38, 1.35);

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch (err) {
      setStatusText(`WebGL 初始化失败：${err instanceof Error ? err.message : String(err)}`);
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.setClearColor(0x000000, 0);
    renderer.toneMappingExposure = isVrm ? 0.86 : 1.08;
    container.appendChild(renderer.domElement);

    // Three-point studio lighting for clean anime shading
    const hemi = new THREE.HemisphereLight(0xf0f6ff, 0x2b3347, isVrm ? 0.65 : 1.05);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff6ec, isVrm ? 0.94 : 1.45);
    keyLight.position.set(1.2, 2.0, 2.2);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0xbad7f4, isVrm ? 1.18 : 0.87);
    rimLight.position.set(-1.3, 0.95, -2.0);
    scene.add(rimLight);

    // World-space target that VRM eyes track
    const actor = new MicroActing(source.format);
    performanceTrack.bind(actor);
    const lookTargetObj = new THREE.Object3D();
    lookTargetObj.position.set(0, 1.42, 2.0);
    scene.add(lookTargetObj);

    let rig: AvatarRig | null = null;
    let player: VrmaPlayer | undefined;
    let portrait: ReturnType<typeof framePortrait>;
    const clock = new THREE.Clock();
    let pitchRollSign = 1;
    const baseRotations = new Map<THREE.Object3D, THREE.Quaternion>();
    const angles = new THREE.Euler(), delta = new THREE.Quaternion();
    const headForward = new THREE.Vector3(), headPosition = new THREE.Vector3();
    function rotateBone(bone: THREE.Object3D | undefined, pitch: number, yaw: number, roll: number) {
      angles.set(pitch * pitchRollSign, yaw, roll * pitchRollSign);
      bone?.quaternion.multiply(delta.setFromEuler(angles));
    }
    let disposed = false;
    setStatusText(`正在加载 ${source.name}…`);
    loadAvatar(source, lookTargetObj).then(avatar => {
      if (disposed) { avatar.dispose(); return; }
      rig = avatar;
      // PMX clips read the inverse bind matrices even when downloads finish after relaxArms.
      player = VrmaPlayer.load(avatar.vrm ?? avatar.root as THREE.SkinnedMesh);
      relaxArms(avatar);
      scene.add(avatar.root);
      portrait = framePortrait(avatar, camera);
      for (const joint of ["spine", "chest", "neck", "head", "leftEye", "rightEye", "rightShoulder", "rightUpperArm", "rightLowerArm"] as const) {
        if (joint === "spine" && !avatar.vrm) continue;
        const bone = avatar.bones[joint];
        if (bone) baseRotations.set(bone, new THREE.Quaternion());
      }
      // VRM 0 faces the camera after a half turn, which reverses its local pitch and roll axes.
      pitchRollSign = avatar.root.getWorldDirection(new THREE.Vector3()).z < 0 ? -1 : 1;
      clock.start();
    }).catch(() => {
      if (!disposed) setStatusText(source.format === "pmx"
        ? "未能加载 PMX：请将 model.pmx 与原贴图目录放入 frontend/public/mmd/"
        : "未能加载 VRM：请选择有效的 .vrm 文件");
    });

    const idle = new IdleBehavior("gentle");
    const neutral = idle.update(0, true);
    const smooth = { ...neutral };
    let lastTick = 0;
    let lastLabel = "";
    let motionStarted = false;
    let gazeWeight = 1;
    let smoothLean = 0;
    let chestBaseY = 0;
    let idleSmile = 0;

    let rafId = 0;

    const animate = () => {
      if (disposed || contextLost) return;
      rafId = requestAnimationFrame(animate);
      const elapsed = clock.getDelta();
      // Keep motion and Ammo physics advancing on the same capped frame step even at low FPS
      const dt = Math.min(elapsed, 1 / 30);
      const t = clock.elapsedTime;

      if (rig) {
        const g = gazeRef.current;
        const interaction = readInteraction();
        const active = interaction.active || interaction.tick !== lastTick || g.glanceMode !== "user";
        lastTick = interaction.tick;
        const motion = player?.update(dt, active);
        if (motion && !motionStarted) {
          motionStarted = true;
          rig.resetPhysics?.();
        }
        for (const [bone, base] of baseRotations) base.copy(bone.quaternion);
        const pose = motion ? neutral : idle.update(dt, active);
        const label = motion?.label || pose.label || source.format.toUpperCase();
        if (label !== lastLabel) {
          lastLabel = label;
          setStatusText(`${source.name} · ${label}`);
        }

        // Let a deliberate look away take over even when the user's face is at the edge of the camera.
        const gazeOffset = Math.max(Math.abs(pose.eyeX), Math.abs(pose.eyeY));
        const follow = pose.state === "attentive" ? 1 : Math.max(0, 1 - 2.5 * gazeOffset);
        const x = g.x * follow, y = g.y * follow;
        const damp = (from: number, to: number, rate: number) => THREE.MathUtils.damp(from, to, rate, dt);
        const headRate = active ? 10 : 6.5;
        smooth.eyeX = damp(smooth.eyeX, THREE.MathUtils.clamp(x + pose.eyeX, -1, 1), 20);
        smooth.eyeY = damp(smooth.eyeY, THREE.MathUtils.clamp(y + pose.eyeY, -1, 1), 20);
        smooth.headX = damp(smooth.headX, -y * 0.24 + pose.headX, headRate);
        smooth.headY = damp(smooth.headY, x * 0.46 + pose.headY, headRate);
        smooth.headZ = damp(smooth.headZ, -x * 0.05 + pose.headZ, headRate);
        gazeWeight = damp(gazeWeight, motion?.isHabit ? 0.15 : 1, active ? 12 : 7);
        smoothLean = damp(smoothLean, g.leanIn, 5);
        smooth.blinkFloor = damp(smooth.blinkFloor, motion?.blinkFloor ?? pose.blinkFloor, 12);
        const mode = interaction.mode ?? (g.glanceMode === "bystander" ? "public" : undefined);
        const acting = performanceTrack.sample(actor, { gazeYaw: x * 0.06, gazePitch: y * 0.03, mode });
        idleSmile = active || mode === "public" ? 0 : damp(idleSmile, motion?.happyAdd ?? pose.happyAdd, 9);

        const { spine, chest, neck, head, leftEye, rightEye } = rig.bones;
        const pitch = smooth.headX * gazeWeight + acting.eyeHead.headPitch;
        const yaw = smooth.headY * gazeWeight + acting.eyeHead.headYaw;
        let chestPitch = smoothLean * 0.1 * gazeWeight;
        if (!motion) {
          const sway = active ? 0 : Math.sin(t * 0.85) * 0.012;
          smooth.spineX = damp(smooth.spineX, pose.spineX, 5);
          smooth.spineZ = damp(smooth.spineZ, pose.spineZ + sway, 5);
          smooth.chestX = damp(smooth.chestX, pose.chestX, 5);
          smooth.breathAmp = damp(smooth.breathAmp, pose.breathAmp, 5);
          const breathe = Math.sin(t * 2) * 0.018 * smooth.breathAmp;
          if (rig.vrm) rotateBone(spine, breathe * 0.4 + smoothLean * 0.08 + smooth.spineX, 0, smooth.spineZ);
          chestPitch += breathe + smooth.chestX;
        }
        const body = acting.upperBody;
        rotateBone(chest, chestPitch + body.chestPitch, yaw * 0.17 + body.chestYaw, body.chestRoll);
        if (chest) {
          chestBaseY = chest.position.y;
          chest.position.y += acting.ambient.breathMeters * portrait.height / 1.6;
        }
        applySpeakingArms(rig, body);
        const headShare = neck ? 0.5 : 1;
        rotateBone(neck, pitch * 0.5, yaw * 0.5, 0);
        rotateBone(head, pitch * headShare, yaw * headShare, smooth.headZ * gazeWeight + acting.eyeHead.headRoll);
        const { head: anchor, height } = portrait;
        const eyeYaw = acting.eyeHead.gazeYaw, eyePitch = acting.eyeHead.gazePitch;
        lookTargetObj.position.set(anchor.x + height * (Math.sin(portrait.orbit) + smooth.eyeX * 0.75 + eyeYaw),
          anchor.y + height * (smooth.eyeY * 0.32 + eyePitch), anchor.z + height * Math.cos(portrait.orbit));
        if (motion && head) {
          headForward.set(0, 0, height * pitchRollSign).applyQuaternion(head.getWorldQuaternion(delta));
          lookTargetObj.position.lerp(headForward.add(head.getWorldPosition(headPosition)), 1 - gazeWeight);
        }
        for (const eye of [leftEye, rightEye]) {
          rotateBone(eye, -(smooth.eyeY * 0.16 + eyePitch) * gazeWeight, (smooth.eyeX * 0.26 + eyeYaw) * gazeWeight, 0);
        }
        rig.express(interaction.renderMouth ?? interaction.mouth, smooth.blinkFloor + (1 - smooth.blinkFloor) * acting.ambient.blink, idleSmile, acting.face);
        rig.update(dt);
      }

      renderer.render(scene, camera);
      if (rig?.bones.chest) rig.bones.chest.position.y = chestBaseY;
      // The mixer can skip unchanged or untracked bones. Leave it the clean pose for its next frame.
      for (const [bone, base] of baseRotations) bone.quaternion.copy(base);
    };
    animate();

    const onContextLost = (event: Event) => {
      event.preventDefault();
      contextLost = true;
      cancelAnimationFrame(rafId);
      setStatusText("WebGL 上下文丢失，正在等待恢复...");
    };
    const onContextRestored = () => {
      if (disposed) return;
      contextLost = false;
      setStatusText(rig ? `${source.name}` : "正在恢复 3D 角色...");
      clock.getDelta();
      animate();
    };
    renderer.domElement?.addEventListener?.("webglcontextlost", onContextLost, false);
    renderer.domElement?.addEventListener?.("webglcontextrestored", onContextRestored, false);

    const onResize = () => {
      if (!container || container.clientWidth <= 0 || container.clientHeight <= 0) return;
      camera.aspect = container.clientWidth / container.clientHeight;
      if (rig) framePortrait(rig, camera, portrait);
      else camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    };
    const resize = new ResizeObserver(onResize);
    resize.observe(container);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      resize.disconnect();
      renderer.domElement?.removeEventListener?.("webglcontextlost", onContextLost, false);
      renderer.domElement?.removeEventListener?.("webglcontextrestored", onContextRestored, false);
      performanceTrack.bind();
      player?.dispose();
      rig?.dispose();
      renderer.dispose();
      renderer.forceContextLoss?.();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [source, gazeRef, readInteraction, performanceTrack]);

  return (
    <div className="stage-wrap" data-format={source?.format ?? "loading"}>
      <div ref={containerRef} className="stage-canvas" />
      <div className="stage-badge">{statusText}</div>
      <StageSubtitle key={subtitleScope} text={subtitle} waiting={waitingForSpeech} />
    </div>
  );
};

export const VrmStage: React.FC<VrmStageProps> = typeof memo === "function" ? memo(VrmStageImpl) : VrmStageImpl;
