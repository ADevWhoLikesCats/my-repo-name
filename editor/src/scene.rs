// Mock scene model backing the outliner / inspector until the engine bridge
// feeds real data in.

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NodeKind {
    World,
    Mesh,
    Baseplate,
    FloorLights,
    Ramps,
    Ramp,
    Car,
    CarPart,
    Light,
}

impl NodeKind {
    pub fn badge(self) -> &'static str {
        match self {
            NodeKind::World => "SCENE",
            NodeKind::Mesh => "MESH + LUA",
            NodeKind::Baseplate => "MESH",
            NodeKind::FloorLights => "EMISSIVE",
            NodeKind::Ramps | NodeKind::Ramp => "PHYSICS",
            NodeKind::Car => "VEHICLE",
            NodeKind::CarPart => "MESH",
            NodeKind::Light => "LIGHT",
        }
    }

    pub fn accent(self) -> u32 {
        match self {
            NodeKind::World => crate::theme::TEXT_DIM,
            NodeKind::Mesh => crate::theme::GREEN,
            NodeKind::Baseplate => crate::theme::ACCENT,
            NodeKind::FloorLights => crate::theme::YELLOW,
            NodeKind::Ramps | NodeKind::Ramp => crate::theme::ORANGE,
            NodeKind::Car => crate::theme::GREEN,
            NodeKind::CarPart => crate::theme::ACCENT,
            NodeKind::Light => crate::theme::YELLOW,
        }
    }
}

#[derive(Clone)]
pub struct OutlinerNode {
    pub id: usize,
    pub name: String,
    pub kind: NodeKind,
    pub depth: usize,
    pub children: usize,
}

pub fn initial_scene() -> Vec<OutlinerNode> {
    vec![
        OutlinerNode { id: 0, name: "World".into(), kind: NodeKind::World, depth: 0, children: 3 },
        OutlinerNode { id: 1, name: "Floor".into(), kind: NodeKind::Baseplate, depth: 1, children: 0 },
        OutlinerNode { id: 2, name: "Cube 1".into(), kind: NodeKind::Mesh, depth: 1, children: 0 },
        OutlinerNode { id: 3, name: "Key Light".into(), kind: NodeKind::Light, depth: 1, children: 0 },
    ]
}

/// (section, key, value) rows shown in the inspector for a node.
pub fn inspector_rows(node: &OutlinerNode) -> Vec<(&'static str, &'static str, String)> {
    match node.kind {
        NodeKind::World => vec![
            ("SCENE", "Gravity", "9.81 m/s²".into()),
            ("SCENE", "Map size", "1000 × 1000 m".into()),
            ("SCENE", "Ramps", format!("{}", node.children)),
            ("RENDER", "Quality", "preset controlled".into()),
        ],
        NodeKind::Mesh => vec![
            ("SCRIPT", "Attached", "Spin.lua".into()),
            ("SCRIPT", "Lifecycle", "Start() / Update(dt)".into()),
            ("SCRIPT", "API", "this.rotate / set_rotation / set_position".into()),
            ("MESH", "Primitive", "cube".into()),
            ("MESH", "Scale", "1 × 1 × 1".into()),
        ],
        NodeKind::Baseplate => vec![
            ("TRANSFORM", "Position", "0.00, 0.00, 0.00".into()),
            ("TRANSFORM", "Scale", "1000 × 1 × 1000".into()),
            ("MATERIAL", "Albedo", "0.24, 0.25, 0.27".into()),
            ("MATERIAL", "Roughness", "0.65".into()),
            ("PHYSICS", "Collider", "static box".into()),
            ("PHYSICS", "Friction", "0.90".into()),
        ],
        NodeKind::FloorLights => vec![
            ("EMISSION", "Color", "2.60, 3.00, 3.40".into()),
            ("EMISSION", "Radiates", "false".into()),
            ("LAYOUT", "Rails", "every 20.7 m".into()),
            ("LAYOUT", "Crossbars", "every 16.5 m".into()),
            ("RENDER", "Object", "floor_lights".into()),
        ],
        NodeKind::Ramps | NodeKind::Ramp => vec![
            ("PHYSICS", "Collider", "static box (slope)".into()),
            ("PHYSICS", "Friction", "0.95".into()),
            ("PHYSICS", "Restitution", "0.02".into()),
            ("LAYOUT", "Count", format!("{}", if node.kind == NodeKind::Ramps { node.children } else { 1 })),
            ("LAYOUT", "Car-relative", "true".into()),
        ],
        NodeKind::Car => vec![
            ("ASSET", "Model", "assets/car.glb".into()),
            ("ASSET", "Triangles", "10 252".into()),
            ("BODY", "Mass", "1200 kg".into()),
            ("BODY", "CoM height", "0.47 m".into()),
            ("DRIVE", "Max speed", "14 m/s".into()),
            ("DRIVE", "Wheelbase", format!("{:.2} m", 2.75)),
            ("DRIVE", "Steering", "bicycle model".into()),
            ("MATERIAL", "Paint", "metallic 0.95 · rough 0.08".into()),
            ("MATERIAL", "Glass", "transmissive".into()),
        ],
        NodeKind::CarPart => {
            let is_glass = node.name == "Glass";
            if is_glass {
                vec![
                    ("MATERIAL", "Type", "glass".into()),
                    ("MATERIAL", "Roughness", "0.03".into()),
                    ("MATERIAL", "IOR", "1.50".into()),
                    ("PHYSICS", "Collider", "box (AABB)".into()),
                ]
            } else if node.name.starts_with("Wheel") {
                vec![
                    ("MATERIAL", "Type", "paint".into()),
                    ("MATERIAL", "Metallic", "0.95".into()),
                    ("MATERIAL", "Roughness", "0.08".into()),
                    ("PHYSICS", "Collider", "box (AABB)".into()),
                ]
            } else {
                vec![
                    ("MATERIAL", "Type", "paint".into()),
                    ("MATERIAL", "Metallic", "0.95".into()),
                    ("MATERIAL", "Roughness", "0.08".into()),
                    ("RENDER", "Triangles", "7 268".into()),
                    ("PHYSICS", "Collider", "box (AABB)".into()),
                ]
            }
        }
        NodeKind::Light => vec![
            ("LIGHT", "Type", "rect area".into()),
            ("LIGHT", "Radiance", "17.0, 15.5, 13.0".into()),
            ("LIGHT", "Height", "150.7 m".into()),
            ("LIGHT", "Size", "132 × 132 m".into()),
        ],
    }
}

pub struct Asset {
    pub name: &'static str,
    pub kind: &'static str,
    pub size: &'static str,
    pub color: u32,
}

pub fn assets() -> Vec<Asset> {
    vec![
        Asset { name: "car.glb", kind: "glTF 2.0", size: "4.1 MB", color: crate::theme::GREEN },
        Asset { name: "raytrace.comp", kind: "shader", size: "23 KB", color: crate::theme::PURPLE },
        Asset { name: "gbuffer.frag", kind: "shader", size: "5 KB", color: crate::theme::PURPLE },
        Asset { name: "ssr.comp", kind: "shader", size: "7 KB", color: crate::theme::PURPLE },
        Asset { name: "ssgi.comp", kind: "shader", size: "6 KB", color: crate::theme::PURPLE },
        Asset { name: "arena.scene", kind: "scene", size: "2 KB", color: crate::theme::ACCENT },
    ]
}
