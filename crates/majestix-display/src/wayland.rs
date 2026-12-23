//! Wayland: the output's image description from the compositor's
//! `wp_color_management_v1`, on a connection of its own (the window's
//! output is matched by its `wl_output` name).

use wayland_client::globals::{GlobalListContents, registry_queue_init};
use wayland_client::protocol::{wl_output, wl_registry};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy as _, QueueHandle, WEnum};
use wayland_protocols::wp::color_management::v1::client::{
    wp_color_management_output_v1::{self, WpColorManagementOutputV1},
    wp_color_manager_v1::{self, WpColorManagerV1},
    wp_image_description_info_v1::{self, WpImageDescriptionInfoV1},
    wp_image_description_v1::{self, WpImageDescriptionV1},
};

use super::compositor::{Collect, CompositorColor, Transfer, named_primaries, primaries};

#[derive(Default)]
struct State {
    /// Each bound output's name (`wl_output.name`, version 4).
    names: Vec<Option<String>>,
    supported: Vec<Transfer>,
    /// The description answered (`ready`), or refused (`failed`).
    ready: Option<bool>,
    info: Collect,
    done: bool,
}

/// The compositor's description of output `name` (else of the only one);
/// `None` without a Wayland compositor that has the protocol.
pub(super) fn query(name: Option<&str>) -> Option<CompositorColor> {
    let conn = Connection::connect_to_env().ok()?;
    let (globals, mut queue): (_, EventQueue<State>) = registry_queue_init(&conn).ok()?;
    let qh = queue.handle();
    let manager: WpColorManagerV1 = globals.bind(&qh, 1..=1, ()).ok()?;
    let outputs: Vec<wl_output::WlOutput> = globals.contents().with_list(|list| {
        list.iter()
            .filter(|g| g.interface == wl_output::WlOutput::interface().name)
            .enumerate()
            .map(|(i, g)| globals.registry().bind(g.name, g.version.min(4), &qh, i))
            .collect()
    });
    let mut state = State {
        names: vec![None; outputs.len()],
        ..State::default()
    };
    queue.roundtrip(&mut state).ok()?;
    let output = match name {
        Some(name) => state
            .names
            .iter()
            .position(|n| n.as_deref() == Some(name))
            .or_else(|| (outputs.len() == 1).then_some(0)),
        None => (outputs.len() == 1).then_some(0),
    }
    .map(|i| &outputs[i])?;
    let cm_output = manager.get_output(output, &qh, ());
    let description = cm_output.get_image_description(&qh, ());
    while state.ready.is_none() {
        queue.blocking_dispatch(&mut state).ok()?;
    }
    let mut color = None;
    if state.ready == Some(true) {
        let _info = description.get_information(&qh, ());
        while !state.done {
            queue.blocking_dispatch(&mut state).ok()?;
        }
        let mut found = std::mem::take(&mut state.info).finish();
        found.supported = std::mem::take(&mut state.supported);
        color = Some(found);
    }
    description.destroy();
    cm_output.destroy();
    manager.destroy();
    for output in outputs {
        if output.version() >= 3 {
            output.release();
        }
    }
    let _ = conn.flush();
    color
}

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for State {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_output::WlOutput, usize> for State {
    fn event(
        state: &mut Self,
        _: &wl_output::WlOutput,
        event: wl_output::Event,
        &index: &usize,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_output::Event::Name { name } = event
            && let Some(slot) = state.names.get_mut(index)
        {
            *slot = Some(name);
        }
    }
}

impl Dispatch<WpColorManagerV1, ()> for State {
    fn event(
        state: &mut Self,
        _: &WpColorManagerV1,
        event: wp_color_manager_v1::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wp_color_manager_v1::Event::SupportedTfNamed { tf } = event {
            state.supported.push(Transfer::named(raw(tf)));
        }
    }
}

impl Dispatch<WpColorManagementOutputV1, ()> for State {
    fn event(
        _: &mut Self,
        _: &WpColorManagementOutputV1,
        _: wp_color_management_output_v1::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpImageDescriptionV1, ()> for State {
    fn event(
        state: &mut Self,
        _: &WpImageDescriptionV1,
        event: wp_image_description_v1::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wp_image_description_v1::Event::Ready { .. }
            | wp_image_description_v1::Event::Ready2 { .. } => {
                state.ready = Some(true);
            }
            wp_image_description_v1::Event::Failed { .. } => state.ready = Some(false),
            _ => {}
        }
    }
}

impl Dispatch<WpImageDescriptionInfoV1, ()> for State {
    fn event(
        state: &mut Self,
        _: &WpImageDescriptionInfoV1,
        event: wp_image_description_info_v1::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        use wp_image_description_info_v1::Event as E;
        let c = &mut state.info;
        match event {
            E::Done => state.done = true,
            E::Primaries {
                r_x,
                r_y,
                g_x,
                g_y,
                b_x,
                b_y,
                w_x,
                w_y,
            } => {
                c.color.primaries = Some(primaries([r_x, r_y, g_x, g_y, b_x, b_y, w_x, w_y]));
            }
            E::PrimariesNamed { primaries } => c.color.primaries = named_primaries(raw(primaries)),
            E::TfNamed { tf } => c.color.transfer = Some(Transfer::named(raw(tf))),
            E::TfPower { eexp } => c.color.transfer = Some(Transfer::Power(eexp)),
            E::Luminances {
                min_lum,
                max_lum,
                reference_lum,
            } => c.luminances(min_lum, max_lum, reference_lum),
            E::TargetPrimaries {
                r_x,
                r_y,
                g_x,
                g_y,
                b_x,
                b_y,
                w_x,
                w_y,
            } => {
                c.target_primaries = Some(primaries([r_x, r_y, g_x, g_y, b_x, b_y, w_x, w_y]));
            }
            E::TargetLuminance { min_lum, max_lum } => c.target_luminance(min_lum, max_lum),
            E::TargetMaxCll { max_cll } => c.color.max_cll = Collect::level(max_cll),
            E::TargetMaxFall { max_fall } => c.color.max_fall = Collect::level(max_fall),
            // The ICC file's descriptor closes when dropped.
            _ => {}
        }
    }
}

/// A protocol enum's value, known to this crate or not.
fn raw<T: Into<u32>>(value: WEnum<T>) -> u32 {
    match value {
        WEnum::Value(v) => v.into(),
        WEnum::Unknown(v) => v,
    }
}
