"""Exercise the actual rigs after the hangar batches static meshes."""
import pytest
import web_scene_harness as harness

pytestmark = pytest.mark.skipif(not harness.available(), reason='needs node and three')


def test_quentin_cables_follow_the_moving_jacks():
    result = harness.run('paul_trap', """
    const S = await import(SHARED_DIR + 'robot_shelf.js');
    const shelf = S.createRobotShelf();
    const slot = shelf.userData.slots[LAB], bot = slot.robot;
    const parts = name => bot.getObjectsByProperty('name', name);
    const plugs = parts('coax-plug'), ports = parts('coax-socket');
    const cables = parts('coax-cable');
    const head = bot.getObjectByName('rf-head');
    out.clearance = Infinity;
    out.bendRadius = Infinity;
    out.counts = [plugs.length, ports.length, cables.length];
    const V = THREE.Vector3;
    const seated = [], lengths = [];
    out.lateral = out.seating = out.gap = 0;
    for (let i = 0; i <= 456; ++i) {
      const t = i/60;
      S.showOff(slot, t);
      bot.userData.tick(t);
      shelf.updateMatrixWorld(true);
      for (const x of [-.3,.3]) for (const z of [-.21,.21]) {
        out.clearance = Math.min(out.clearance, new V(x,0,z).applyMatrix4(head.matrix).y - 1.26);
      }
      const k = bot.userData.state.plug;
      for (const plug of plugs) {
        const sameSide = x => x * plug.position.x > 0;
        const port = ports.find(o => sameSide(o.position.x));
        const cable = cables.find(o => sameSide(o.geometry.attributes.position.getX(0)));
        if (k >= .78) {
          const local = new THREE.Matrix4().copy(port.matrixWorld).invert().multiply(plug.matrixWorld);
          const tip = new V(0,.21,0).applyMatrix4(local);
          const shoulder = new V(0,.16,0).applyMatrix4(local);
          out.lateral = Math.max(out.lateral, Math.hypot(tip.x,tip.z), Math.hypot(shoulder.x,shoulder.z));
          if (k >= .999999) {
            seated.push(port.getWorldPosition(new V()).y);
            out.seating = Math.max(out.seating, Math.abs(tip.y-.012), Math.abs(shoulder.y-.062));
          }
        }
        // The centre of the last ring should meet the rubber strain relief.
        const pos = cable.geometry.attributes.position;
        let last, previous, length = 0;
        for (let j = 0; j < pos.count; j += 9) {
          const centre = new V().fromBufferAttribute(pos,j)
            .add(new V().fromBufferAttribute(pos,j+4)).multiplyScalar(.5);
          if (last) {
            const segment = centre.clone().sub(last);
            length += segment.length();
            if (previous) {
              // Circumradius through three consecutive cable rings.
              const twiceArea = new V().crossVectors(previous, segment).length() * 2;
              const chord = new V().addVectors(previous, segment).length();
              if (twiceArea) out.bendRadius = Math.min(out.bendRadius,
                chord * previous.length() * segment.length() / twiceArea);
            }
            previous = segment;
          }
          last = centre;
        }
        out.gap = Math.max(out.gap, last.distanceTo(plug.position));
        lengths.push(length);
      }
    }
    out.motion = Math.max(...seated) - Math.min(...seated);
    out.stretch = Math.max(...lengths) - Math.min(...lengths);
    """, scene=False)
    assert result['counts'] == [2, 2, 2]
    assert result['motion'] > .02
    assert result['clearance'] > .02
    assert result['bendRadius'] > .024  # no tighter than the radius of the cable
    for field in ('lateral', 'seating', 'gap'):
        assert result[field] < 1e-6, result
    assert result['stretch'] < .005, result


def test_plumage_and_expressions_survive_batching():
    result = harness.run('dark_focus_tweezer', """
    const S = await import(SHARED_DIR + 'robot_shelf.js');
    const slots = S.createRobotShelf().userData.slots;
    const sheets = slots[LAB].robot.getObjectsByProperty('name', 'plumage');
    out.sheets = sheets.filter(m => m.material.vertexColors &&
      m.geometry.attributes.color.count === m.geometry.attributes.position.count).length;
    const ali = slots.coherent_scattering_cavity;
    const faces = new Set();
    for (let i = 0; i < 90; i++) {
      S.showOff(ali, i/10);
      ali.robot.userData.tick(i/10);
      faces.add(ali.robot.userData.state.face);
    }
    out.faces = faces.size;
    """, scene=False)
    assert result == {'sheets': 6, 'faces': 7}  # body, wings, mask, two hinged ear tufts


def test_tracks_match_the_floor_and_jets_stay_above_it():
    result = harness.run('free_space_tweezer', """
    const S = await import(SHARED_DIR + 'robot_shelf.js');
    const slot = S.createRobotShelf().userData.slots[LAB], bot = slot.robot;
    const belts = bot.getObjectsByProperty('name','track-links');
    const marker = new THREE.Matrix4();
    const at = (time) => {
      S.showOff(slot,time);
      bot.userData.tick(time);
      return belts.map(belt => {
        // Follow a tread that stays on the straight bottom run for these samples.
        belt.getMatrixAt(belt.count/2+5,marker);
        return marker.elements[14];
      });
    };
    const contact = at(0);
    out.slip = 0;
    for (const p of [.1,.4,.6,.87]) {
      at(p).forEach((z,i) => {out.slip = Math.max(out.slip,Math.abs(z+bot.position.z-contact[i]));});
    }
    const turn = at(2.0);
    out.counterRotate = (turn[0]-contact[0])*(turn[1]-contact[1]) < 0;
    out.flames = 0;
    out.clearance = Infinity;
    for (let i=0; i<=120; i++) {
      at(3+i/60);
      for (const jet of bot.userData.jets) if (jet.visible) {
        out.flames++;
        out.clearance = Math.min(out.clearance,bot.position.y+jet.position.y-jet.scale.y);
      }
    }
    """, scene=False)
    assert result['slip'] < 1e-6
    assert result['counterRotate']
    assert result['flames'] > 120
    assert result['clearance'] >= 0


def test_magnus_lifts_six_feet_in_sequence_on_a_live_field():
    result = harness.run('magnetic_trap', """
    const S = await import(SHARED_DIR + 'robot_shelf.js');
    const slot = S.createRobotShelf().userData.slots[LAB], bot = slot.robot;
    const feet = bot.getObjectsByProperty('name','spider-ankle');
    const point = new THREE.Vector3(), lifted = new Map();
    out.lowest = 1;
    out.support = 1;
    for (let i=0; i<=384; ++i) {
      const t=i/60;
      S.showOff(slot,t);
      bot.userData.tick(t);
      bot.updateMatrixWorld(true);
      const heights = feet.map(foot => {
        const y = slot.anchor.worldToLocal(foot.getWorldPosition(point)).y-.07;
        if (y>.001 && !lifted.has(foot)) lifted.set(foot,i);
        return y;
      });
      const lowest = Math.min(...heights);
      out.lowest = Math.min(out.lowest,lowest);
      if (lowest>.001) out.support = Math.min(out.support,bot.userData.state.lev);
      out.end = Math.max(...heights);
    }
    out.lifts = new Set(lifted.values()).size;
    """, scene=False)
    assert result['lifts'] == 6
    assert result['support'] > .99
    assert result['lowest'] > -1e-6
    assert abs(result['end']) < 1e-6


def test_ali_stops_to_measure_multiple_heights():
    result = harness.run('coherent_scattering_cavity', """
    const S = await import(SHARED_DIR + 'robot_shelf.js');
    const slot = S.createRobotShelf().userData.slots[LAB], bot = slot.robot;
    const head = bot.getObjectByName('measuring-head');
    const target = bot.getObjectByName('range-finder');
    const marks = new Set(), depths = new Set();
    out.errors = 0;
    for (let i=0; i<960; ++i) {
      S.showOff(slot,i/60);
      bot.userData.tick(i/60);
      if (head.position.y < .45) out.errors++;
      if (bot.userData.state.reading > .99) {
        if (!target.visible || Math.abs(bot.userData.state.travel)>.001) out.errors++;
        marks.add(Math.round(head.parent.position.x*100));
        depths.add(Math.round(head.position.y*10));
      }
    }
    out.marks = marks.size;
    out.depths = depths.size;
    """, scene=False)
    assert result['marks'] >= 6 and result['depths'] >= 3
    assert result['errors'] == 0


def test_twins_roll_without_slipping_and_exchange_in_a_photon_burst():
    result = harness.run('two_tone_entanglement', """
    const S = await import(SHARED_DIR + 'robot_shelf.js');
    const slot = S.createRobotShelf().userData.slots[LAB], bot = slot.robot;
    const wheels = bot.getObjectsByProperty('name','photon-wheel');
    const burst = bot.getObjectByName('quantum-sparkle');
    out.wheels = wheels.length;
    const screen = bot.getObjectByName('entanglement-display');
    const heads = bot.userData.heads.map(h=>h.object);
    const packets = bot.getObjectsByProperty('name','exchange-photon');
    out.screenDrift = out.signal = 0;
    out.minHead = 1;
    let rest;
    out.error = out.roll = out.bursts = 0;
    let active = false;
    for(let i=0;i<740;i++) {
      const t=i/60;
      S.showOff(slot,t);
      bot.userData.tick(t);
      if (t>=5 && t<8.6) {
        screen.updateWorldMatrix(true,false);
        rest ??= screen.matrixWorld.clone();
        const drift = screen.matrixWorld.elements.map((x,j)=>Math.abs(x-rest.elements[j]));
        out.screenDrift = Math.max(out.screenDrift,...drift);
        out.minHead = Math.min(out.minHead,Math.max(...heads.map(h=>h.scale.y)));
        out.signal = Math.max(out.signal,packets[0].position.x-packets[1].position.x);
      }
      const yaw = bot.rotation.y;
      for(const wheel of wheels) {
        const travel = wheel.rotation.x*.22 + wheel.position.x*yaw;
        out.error = Math.max(out.error,Math.abs(travel-.43*yaw));
        out.roll = Math.max(out.roll,Math.abs(wheel.rotation.x));
      }
      if (!active && burst.visible) out.bursts++;
      active = burst.visible;
      if (i===390) out.swapped = Math.abs(bot.getObjectByName('swivel').rotation.y-Math.PI)<.001;
    }
    out.parked = !active && bot.position.length()<.001 && bot.userData.state.top===1;
    """, scene=False)
    assert result['wheels'] == 2 and result['roll'] > 1
    assert result['error'] < 1e-6
    assert result['screenDrift'] < 1e-6 and result['signal'] > .26 and result['minHead'] < .01
    assert result['swapped'] and result['bursts'] == 2 and result['parked']


def test_freida_tracks_the_moving_spot_with_the_driver_tip():
    result = harness.run('free_space_tweezer', """
    const S = await import(SHARED_DIR + 'robot_shelf.js');
    const slot = S.createRobotShelf().userData.slots[LAB], bot = slot.robot;
    const stylus = bot.getObjectByName('alignment-pointer');
    const mark = bot.getObjectByName('beam-centroid');
    const screen = bot.getObjectByName('beam-profiler');
    const tip = new THREE.Vector3();
    out.error = out.excursion = 0;
    for (let i=0;i<=120;i++) {
      const t=6.9+i/60;
      S.showOff(slot,t);
      bot.userData.tick(t);
      screen.worldToLocal(stylus.localToWorld(tip.set(0,.26,0)));
      tip.sub(mark.position);
      out.error = Math.max(out.error,Math.hypot(tip.x,tip.y),Math.abs(tip.z-.028));
      out.final = Math.hypot(mark.position.x,mark.position.y);
      out.excursion = Math.max(out.excursion,out.final);
    }
    """, scene=False)
    assert result['excursion'] > .06 and result['final'] < .001
    assert result['error'] < 1e-6


def test_owl_opening_beat_does_not_depend_on_time_since_page_load():
    result = harness.run('dark_focus_tweezer', """
    const S = await import(SHARED_DIR + 'robot_shelf.js');
    const slot = S.createRobotShelf().userData.slots[LAB], bot = slot.robot;
    const neck = bot.getObjectByName('owl-gimbal');
    const plate = bot.getObjectByName('owl-faceplate');
    const shell = bot.getObjectByName('owl-shell');
    out.neckMotion = out.roll = out.rollDistance = out.earlyRoll = 0;
    let lastRoll = 0;
    const wing = bot.children.find(c => c.position.x===.27 && c.position.y===1.04);
    let last = 0;
    out.speed = out.preen = out.inverted = 0;
    for (let i=0;i<=1180;i++) {
      const t=i/60;
      S.showOff(slot,t,1-Math.exp(-10*t));
      bot.userData.tick(t+837);
      if (i<180) out.speed = Math.max(out.speed,60*Math.abs(wing.rotation.z-last));
      last = wing.rotation.z;
      out.inverted = Math.max(out.inverted,-Math.cos(plate.rotation.z));
      out.roll = Math.max(out.roll,plate.rotation.z);
      out.rollDistance += Math.abs(plate.rotation.z-lastRoll);
      lastRoll = plate.rotation.z;
      if (t<7.4) out.earlyRoll = Math.max(out.earlyRoll,Math.abs(plate.rotation.z));
      if (i===286) out.back = Math.cos(neck.rotation.y);
      if (i===390) out.turn = neck.rotation.y;
      out.neckMotion = Math.max(out.neckMotion,Math.abs(neck.position.y-1.354),
        Math.abs(neck.rotation.z),Math.abs(shell.rotation.z));
      if (t>13) out.preen = Math.max(out.preen,Math.min(-wing.rotation.x,neck.rotation.x));
    }
    out.rest = Math.abs(neck.rotation.z);
    """, scene=False)
    assert .9 < result['speed'] < 2.5
    assert result['back'] < -.98 and 6.15 < result['turn'] < 6.42
    assert result['earlyRoll'] < 1e-6 and result['inverted'] > .99
    assert 3.14 < result['roll'] < 3.15 and 6.28 < result['rollDistance'] < 6.29
    assert result['neckMotion'] < .21 and result['preen'] > .6
    assert result['rest'] < .07


def test_magnus_keeps_the_supporting_tripod_planted_on_the_bench():
    result = harness.run('magnetic_trap', """
    const S = await import(SHARED_DIR + 'robot_shelf.js');
    const slot = S.createRobotShelf().userData.slots[LAB], bot = slot.robot;
    const guide = (await import(SHARED_DIR+'../ux/robot_script.js')).ROBOT_GUIDES[LAB];
    const spot = guide.spots[0], look = guide.action.look;
    const feet = bot.getObjectsByProperty('name','spider-ankle');
    const body = bot.getObjectByName('spider-body');
    const state = bot.userData.state;
    state.pivot = Math.atan2(look[0]-spot.x,look[2]-spot.z)-spot.yaw;
    const last = new Map(), p = new THREE.Vector3();
    out.slip = out.lift = out.travel = 0;
    out.support = 6;
    for(let i=0;i<=480;i++) {
      state.walk = 1-Math.abs(1-i/240);
      bot.userData.tick(i/120);
      out.travel = Math.max(out.travel,body.position.length());
      let planted = 0;
      for(const foot of feet) {
        bot.worldToLocal(foot.getWorldPosition(p));
        p.y -= .07;
        out.lift = Math.max(out.lift,p.y);
        if(Math.abs(p.y)<1e-7) {
          planted++;
          if(last.has(foot)) out.slip = Math.max(out.slip,last.get(foot).distanceTo(p));
          last.set(foot,p.clone());
        } else last.delete(foot);
      }
      out.support = Math.min(out.support,planted);
    }
    out.home = body.position.length()+Math.abs(body.rotation.y);
    """, scene=False)
    assert result['support'] >= 3 and result['lift'] > .12
    assert result['travel'] > .2 and result['home'] < 1e-6
    assert result['slip'] < 1e-6
