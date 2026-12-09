import * as THREE from 'three';
import { GLTFLoader } from './vendor/GLTFLoader.js';
import { OrbitControls } from './vendor/OrbitControls.js';

const bridge = await new Promise(resolve => {
    new QWebChannel(qt.webChannelTransport, channel => resolve(channel.objects.bridge));
});
const notice = document.getElementById('notice');
const selection = document.getElementById('selection');
const notify = text => { notice.textContent = text; notice.hidden = !text; };
let renderer, scene, camera, controls, grid, axes;
let original = null, voxels = null, preview = null;
let voxelColors = null, blockColors = null, blockIds = null;
let activeMode = 'original', generation = 0;
let meshInfo = null;

function release(object) {
    if (!object) return;
    scene.remove(object);
    const geometries = new Set(), materials = new Set(), textures = new Set();
    object.traverse(child => {
        if (child.geometry) geometries.add(child.geometry);
        for (const material of [].concat(child.material || [])) {
            materials.add(material);
            for (const value of Object.values(material)) if (value?.isTexture) textures.add(value);
        }
    });
    for (const resource of [...geometries, ...materials, ...textures]) resource.dispose();
    object.dispose?.();
}

function frame() {
    const object = activeMode === 'original' ? original : voxels;
    if (!object) return;
    const box = new THREE.Box3().setFromObject(object);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const radius = Math.max(size.length() / 2, 0.1);
    const halfFov = THREE.MathUtils.degToRad(camera.fov / 2);
    const distance = radius / Math.sin(Math.min(halfFov, Math.atan(Math.tan(halfFov) * camera.aspect)));
    const direction = camera.position.clone().sub(controls.target).normalize();
    if (direction.lengthSq() === 0) direction.set(1, 0.7, 1).normalize();
    controls.target.copy(center);
    camera.position.copy(center).addScaledVector(direction, distance * 1.12);
    camera.near = 0.005;
    camera.far = Math.max(100, distance * 20);
    camera.updateProjectionMatrix();
    controls.update();
}

function setMode(mode) {
    activeMode = mode;
    if (original) original.visible = mode === 'original';
    if (voxels) {
        voxels.visible = mode !== 'original';
        voxels.instanceColor = mode === 'minecraft' ? blockColors : voxelColors;
        voxels.material.needsUpdate = true;
    }
    selection.hidden = true;
    document.getElementById('view-label').textContent = {
        original: 'ORIGINAL MESH', voxels: 'COLORED VOXELS', minecraft: 'MINECRAFT BLOCKS'
    }[mode];
    const sampled = preview?.sampled && mode !== 'original';
    notify(sampled ? `Large result: displaying ${preview.count.toLocaleString()} of ${preview.surface.toLocaleString()} surface voxels. Exports keep the full result.` : '');
}

async function loadModel(command) {
    const request = ++generation;
    release(original);
    release(voxels);
    original = voxels = preview = voxelColors = blockColors = blockIds = meshInfo = null;
    document.getElementById('empty').hidden = true;
    setMode('original');
    notify('Loading model and textures…');
    try {
        const gltf = await new GLTFLoader().loadAsync(command.url);
        if (request !== generation) { release(gltf.scene); return; }
        const object = gltf.scene;
        object.updateMatrixWorld(true);
        let triangles = 0;
        object.traverse(child => {
            if (child.isMesh) {
                const geometry = child.geometry;
                triangles += (geometry.index?.count || geometry.attributes.position.count) / 3;
            }
        });
        const box = new THREE.Box3().setFromObject(object);
        if (box.isEmpty() || !triangles) throw new Error('The selected scene contains no renderable mesh.');
        const size = box.getSize(new THREE.Vector3());
        if (Math.max(size.x, size.y, size.z) <= 0) throw new Error('The model has no spatial extent.');
        const center = box.getCenter(new THREE.Vector3());
        const scale = 2.4 / Math.max(size.x, size.y, size.z);
        const wrapper = new THREE.Group();
        wrapper.add(object);
        wrapper.scale.setScalar(scale);
        wrapper.position.copy(center).multiplyScalar(-scale);
        release(original);
        release(voxels);
        original = wrapper;
        voxels = preview = voxelColors = blockColors = blockIds = null;
        scene.add(original);
        grid.position.y = -size.y * scale / 2 - 0.006;
        axes.position.set(-1.8, grid.position.y + 0.002, -1.8);
        document.getElementById('empty').hidden = true;
        meshInfo = {triangles: Math.round(triangles), token: command.token};
        setMode('original');
        frame();
        bridge.report('model', JSON.stringify(meshInfo));
    } catch (error) {
        if (request === generation) {
            document.getElementById('empty').hidden = false;
            notify(`Could not load model: ${error.message}`);
            bridge.report('error', JSON.stringify({message: error.message, token: command.token}));
        }
    }
}

function colorAttribute(bytes) {
    const values = new Float32Array(bytes.length);
    const color = new THREE.Color();
    for (let i = 0; i < bytes.length; i += 3) {
        color.setRGB(bytes[i]/255, bytes[i+1]/255, bytes[i+2]/255, THREE.SRGBColorSpace);
        values[i] = color.r; values[i+1] = color.g; values[i+2] = color.b;
    }
    return new THREE.InstancedBufferAttribute(values, 3);
}

async function loadPreview(command) {
    const request = generation;
    try {
        const response = await fetch(command.url);
        if (!response.ok) throw new Error('Could not read voxel preview.');
        const buffer = await response.arrayBuffer();
        if (request !== generation) return;
        const header = new DataView(buffer);
        const count = header.getUint32(4, true);
        if (header.getUint32(0, true) !== 0x31505856 || buffer.byteLength !== 8+count*20) {
            throw new Error('Invalid voxel preview data.');
        }
        const positions = new Float32Array(buffer, 8, count*3);
        const colors = new Uint8Array(buffer, 8+count*12, count*3);
        const minecraft = new Uint8Array(buffer, 8+count*15, count*3);
        blockIds = new Uint16Array(buffer, 8+count*18, count);
        voxelColors = colorAttribute(colors);
        blockColors = colorAttribute(minecraft);
        const geometry = new THREE.BoxGeometry(1, 1, 1);
        const material = new THREE.MeshStandardMaterial({roughness: 0.85, metalness: 0});
        const instances = new THREE.InstancedMesh(geometry, material, count);
        const shape = command.shape;
        const scale = 2.4 / Math.max(...shape);
        const matrix = new THREE.Matrix4();
        for (let i = 0; i < count; i++) {
            matrix.makeTranslation(positions[i*3]+0.5, positions[i*3+1]+0.5, positions[i*3+2]+0.5);
            instances.setMatrixAt(i, matrix);
        }
        instances.scale.setScalar(scale);
        instances.position.set(-shape[0]*scale/2, -shape[1]*scale/2, -shape[2]*scale/2);
        instances.instanceMatrix.needsUpdate = true;
        instances.computeBoundingSphere();
        release(voxels);
        voxels = instances;
        preview = command;
        scene.add(voxels);
        setMode('voxels');
        bridge.report('preview', JSON.stringify({count}));
    } catch (error) {
        if (request === generation) {
            notify(error.message);
            bridge.report('preview-error', JSON.stringify({message: error.message}));
        }
    }
}

try {
    renderer = new THREE.WebGLRenderer({antialias: true, powerPreference: 'high-performance'});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.4;
    document.getElementById('viewport').appendChild(renderer.domElement);
    scene = new THREE.Scene();
    scene.background = new THREE.Color('#171b22');
    camera = new THREE.PerspectiveCamera(40, 1, 0.005, 100);
    camera.position.set(3.5, 2.5, 3.5);
    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.1;
    controls.minDistance = 0.1;
    controls.maxDistance = 60;
    scene.add(new THREE.HemisphereLight(0xdde9ff, 0x766b52, 2.5));
    const key = new THREE.DirectionalLight(0xffffff, 3.5);
    key.position.set(3, 5, 4);
    scene.add(key);
    const rim = new THREE.DirectionalLight(0x9cbcff, 2);
    rim.position.set(-4, 1, -2);
    scene.add(rim);
    grid = new THREE.GridHelper(10, 50, 0x697686, 0x384454);
    grid.material.transparent = true;
    grid.material.opacity = 0.4;
    grid.position.y = -1.2;
    scene.add(grid);
    axes = new THREE.AxesHelper(0.3);
    axes.position.set(-1.8, -1.19, -1.8);
    scene.add(axes);
    const resize = () => {
        const width = window.innerWidth, height = window.innerHeight;
        renderer.setSize(width, height);
        camera.aspect = width/height;
        camera.updateProjectionMatrix();
    };
    window.addEventListener('resize', resize);
    resize();
    renderer.setAnimationLoop(() => {
        if (document.hidden) return;
        controls.update();
        renderer.render(scene, camera);
    });
    renderer.domElement.addEventListener('webglcontextlost', event => {
        event.preventDefault();
        notify('The graphics context was lost. Reopen the application to restore the viewport.');
        bridge.report('renderer-error', JSON.stringify({message: 'Graphics context lost.'}));
    });
    const raycaster = new THREE.Raycaster();
    let pointerStart;
    renderer.domElement.addEventListener('pointerdown', event => {pointerStart = [event.clientX, event.clientY];});
    renderer.domElement.addEventListener('pointerup', event => {
        if (activeMode !== 'minecraft' || !voxels || !pointerStart) return;
        if (Math.hypot(event.clientX-pointerStart[0], event.clientY-pointerStart[1]) > 4) return;
        raycaster.setFromCamera(new THREE.Vector2(event.clientX/window.innerWidth*2-1, 1-event.clientY/window.innerHeight*2), camera);
        const hit = raycaster.intersectObject(voxels)[0];
        selection.hidden = !hit;
        if (hit) selection.textContent = preview.palette[blockIds[hit.instanceId]];
    });
    bridge.command.connect(message => {
        const command = JSON.parse(message);
        if (command.type === 'model') loadModel(command);
        if (command.type === 'preview') loadPreview(command);
        if (command.type === 'mode') setMode(command.mode);
        if (command.type === 'frame') frame();
        if (command.type === 'grid') {grid.visible = command.visible; axes.visible = command.visible;}
        if (command.type === 'rotate') controls.autoRotate = command.enabled;
    });
    window.viewerState = () => ({mode: activeMode, original: Boolean(original), voxels: voxels?.count || 0, triangles: meshInfo?.triangles || 0, renderer: renderer.info.render});
    bridge.report('ready', '{}');
} catch (error) {
    notify(`3D rendering could not start: ${error.message}`);
    bridge.report('renderer-error', JSON.stringify({message: error.message}));
}
