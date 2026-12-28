"""Check the actual six lab scenes, including the parts of the journey inside the bays."""
import pytest
import web_scene_harness as harness


ATTACH_GUIDE = """
    const create = document.createElement;
    document.createElement = tag => {
      const e = create(tag);
      e.style.setProperty = noop;
      e.dataset = {};
      return e;
    };
    document.body.style.setProperty = noop;
    const r = R.attach({key:LAB, sceneApp:app, botPreview:true, workspace:{onRender:noop}});
"""


@pytest.mark.skipif(not harness.available(), reason='needs node and three')
@pytest.mark.parametrize('lab', [
    'free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap',
    'magnetic_trap', 'two_tone_entanglement', 'dark_focus_tweezer',
])
def test_guide_clearance(lab):
    result = harness.run(lab, """
    const S = await import(SHARED_DIR + 'robot_shelf.js');
    const R = await import(SHARED_DIR + '../ux/robot.js');
    const guide = (await import(SHARED_DIR + '../ux/robot_script.js')).ROBOT_GUIDES[LAB];
    const shelf = S.createRobotShelf(app.mats);
    app.scene.add(shelf);
    const dock = shelf.userData.placeOf(LAB);
    const bot = shelf.userData.undock(LAB);
    const layout = R.benchLayout(app, bot);
    const { spot, report } = R.chooseSpot(bot, guide.spots, layout, guide.bench);
    out.report = report;
    if (spot) {
      out.left = spot.x-layout.table.min.x;
      out.front = layout.table.max.z-spot.z;
      const bench = {pos:[spot.x,0,spot.z],yaw:spot.yaw,scale:spot.scale};
      const solids = R.travelSolids(app, [shelf,bot]);
      const size = R.robotSize(bot);
      const kind = guide.entrance;
      out.errors = [];
      for (const [from,to] of [[dock,bench],[bench,dock]]) {
        const route = S.planRoute(kind, from, to, solids, size, layout.table);
        if (!route.clear) out.errors.push(S.journeyHits(kind, from, to, route, solids, size)[0]);
        // Both directions must start and finish at rest on the chosen surface.
        for (const [u,rest] of [[.0001,from],[.9999,to]]) {
          const p = S.travelPose(kind,from,to,u,route);
          if (p.pos.some((x,i) => Math.abs(x-rest.pos[i])>.0001) ||
              Math.abs(p.yaw-rest.yaw)>.001 || Math.abs(p.pitch)+Math.abs(p.roll)>.001)
            out.errors.push(['contact',u,p]);
        }
        for (let i=0;i<=240;i++) {
          const p = S.travelPose(kind, from, to, i/240, route);
          const end = from.dock ? i : 240-i;
          if (LAB==='paul_trap' && (p.rotors || bot.userData.rotorRig ||
              (i>60 && i<180 && !(p.charge>.99)))) out.errors.push(['rf',i]);
          if (end < 38 && (p.rotors || p.flap || Math.abs(p.yaw-dock.yaw)>.001 ||
              Math.abs(p.scale-dock.scale)>.001)) out.errors.push(['bay',i]);
          const hit = S.poseBoxes(p,size).find(b => b.min[1] < -1e-5 &&
            b.min[0] < layout.table.max.x && b.max[0] > layout.table.min.x &&
            b.min[2] < layout.table.max.z && b.max[2] > layout.table.min.z);
          if (hit) out.errors.push(['table',i,hit]);
        }
      }
    }
    """)
    assert result['report']['ok'], result
    assert 0 < result['left'] < 2 and 0 < result['front'] < 2.2, result
    assert not result['errors'], result['errors'][:3]


@pytest.mark.skipif(not harness.available(), reason='needs node and three')
def test_hangar_waits_for_touchdown_and_remembers_the_last_selection():
    result = harness.run('free_space_tweezer', """
    const R = await import(SHARED_DIR + '../ux/robot.js');
    const { ROBOT_GUIDES } = await import(SHARED_DIR + '../ux/robot_script.js');
    const lines = Object.values(ROBOT_GUIDES).flatMap(g => [g.hangar.in,g.hangar.out]);
    out.lines = new Set(lines.filter(Boolean)).size;
    """ + ATTACH_GUIDE + """
    r.call();
    r.openRobotDock();
    r.openRobotDock('magnetic_trap');
    out.queued = !r.select.open && r.select.pending==='magnetic_trap';
    r.state.travel.t0 -= r.state.travel.T+1;
    r.frame();
    out.waitForChute = r.state.phase==='landed' && !r.select.open && !r.state.open;
    r.state.landedAt -= 4;
    r.frame();
    out.open = r.select.open && r.select.cards[r.select.index].dataset.lab==='magnetic_trap';
    r.closeRobotDock(false);
    r.sendHome();
    r.openRobotDock();
    out.returning = !r.select.open && !!r.select.pending;
    r.state.travel.t0 -= r.state.travel.T+1;
    r.frame();
    out.docked = r.state.phase==='away' && r.select.open && !r.select.pending;
    """)
    assert result['lines'] == 12
    assert all(result[key] for key in ('queued', 'waitForChute', 'open', 'returning', 'docked')), result


@pytest.mark.skipif(not harness.available(), reason='needs node and three')
@pytest.mark.parametrize('lab,joint', [
    ('free_space_tweezer', 'steer'), ('coherent_scattering_cavity', 'lower'),
    ('paul_trap', 'show'), ('magnetic_trap', 'walk'),
    ('two_tone_entanglement', 'steer'), ('dark_focus_tweezer', 'turn'),
])
def test_departure_retracts_the_interrupted_job(lab, joint):
    result = harness.run(lab, """
    const R = await import(SHARED_DIR + '../ux/robot.js');
    """ + ATTACH_GUIDE + """
    const s = r.state;
    r.call();
    s.travel.t0 -= s.travel.T + .01;
    r.frame();
    s.landedAt -= 4;
    r.replayJob();
    s.jobT0 -= 1.12;
    r.frame();
    const rs = s.robot.userData.state;
    const pos = s.robot.position.clone();
    const key = '""" + joint + """';
    out.before = rs[key];
    r.sendHome();
    out.start = rs[key];
    out.snap = s.robot.position.distanceTo(pos);
    const tr = s.travel;
    tr.t0 -= tr.park.duration * .5;
    r.frame();
    out.mid = rs[key];
    out.bench = s.robot.position.y;
    tr.t0 -= tr.park.duration * .5;
    r.frame();
    out.end = rs[key];
    tr.t0 -= tr.T + .01;
    r.frame();
    out.docked = s.phase === 'away';
    """)
    assert abs(result['before']) > .02
    assert result['start'] == result['before'] and result['snap'] < 1e-6
    assert 0 < abs(result['mid']) < abs(result['start'])
    assert abs(result['bench']) < 1e-6 and abs(result['end']) < 1e-6
    assert result['docked']


@pytest.mark.skipif(not harness.available(), reason='needs node and three')
@pytest.mark.parametrize('lab', ['magnetic_trap', 'paul_trap'])
def test_field_reaches_each_surface_on_arrival_and_departure(lab):
    result = harness.run(lab, """
    const R = await import(SHARED_DIR + '../ux/robot.js');
    const {FLOOR_Y} = await import(SHARED_DIR+'optics_bench.js');
    const {SHELF} = await import(SHARED_DIR+'robot_shelf.js');
    const {overviewZoom} = await import(SHARED_DIR+'bot_preview.js');
    app.camera.zoom = overviewZoom(LAB,app.camera.aspect);
    app.camera.updateProjectionMatrix();
    """ + ATTACH_GUIDE + """
    const s = r.state;
    const contact = new THREE.Vector3(), edge = new THREE.Vector3();
    const tip = new THREE.Vector3(), local = new THREE.Vector3();
    const sight = new THREE.Ray();
    // Hold the frame clock fixed while stepping the travel start time.
    Object.defineProperty(window.performance,'now',{value:()=>1000});
    const shots = [];
    // Simulate arriving at each camera bookmark. During each crossing the
    // camera should hold the wide view, independent of the guide's pose.
    app.diegetic.flyTo = (pos,target) => {
      shots.push([pos,target]);
      app.camera.position.fromArray(pos);
      app.controls.target.fromArray(target);
      app.camera.lookAt(app.controls.target);
      app.camera.updateMatrixWorld();
    };
    out.error = out.offscreen = 0;
    out.trips = [];
    r.call();
    for (let dir=0;dir<2;dir++) {
      if (dir) r.sendHome();
      const bot = s.robot;
      const fields = bot.userData.levitation.children.map(root => ({
        root, pad:root.getObjectByName('pressure-wave'), column:root.getObjectByName('lift-column'),
        arcs:root.getObjectByName('rf-arcs'), sparks:root.getObjectByName('rf-sparks')
      }));
      const dock = r.shelf.userData.placeOf(LAB);
      const tr = s.travel;
      const t0 = tr.t0;
      const start = shots.length;
      let floor = 0, desk = 0, shelf = 0, inFront = 0;
      let shelfOverlap = 0, deskOverlap = 0, previous = dir ? 1 : -1, maxStep = 0;
      for(let i=1;i<400;i++) {
        tr.t0 = t0 - tr.T*i/400;
        r.frame();
        const {x,y,z} = bot.position;
        const inBay = Math.abs(r.shelf.worldToLocal(local.copy(bot.position)).z)<=SHELF.depth/2 &&
          Math.abs(local.x)<=SHELF.width/2;
        const nearShelf = Math.abs(local.x)<=SHELF.width/2 && Math.abs(local.z)<3.5;
        const onTable = Math.abs(x)<=8.8 && Math.abs(z)<=5.4;
        const surface = inBay ? dock.pos[1] : onTable ? 0 : FLOOR_Y;
        if (!bot.userData.levitation.visible) {
          if (y-surface>.001) throw Error('unpowered flight');
          continue;
        }
        if (inBay) shelf++;
        else if (onTable) desk++;
        else {
          floor++;
          if (z>5.4) inFront++;
        }
        let power = 0, onDesk = 0, onShelf = 0;
        for (const {root,pad,column,arcs,sparks} of fields) {
          if (!root.visible) continue;
          const uniforms = pad.material.uniforms;
          const {bend, power:light} = uniforms;
          if (LAB==='paul_trap') {
            // Each burst travels with its own surface and shares the same
            // power as the arc, even while both projections are visible.
            if (sparks.parent!==pad.parent || sparks.material.uniforms!==uniforms ||
                arcs.material.uniforms!==uniforms || uniforms.footprint.value!==pad.scale.x ||
                uniforms.gap.value!==column.scale.y) throw Error('detached spark burst');
          } else if (arcs || sparks) throw Error('electric discharge on Magnus');
          power += light.value;
          pad.getWorldPosition(contact);
          pad.localToWorld(edge.set(.55,.2,0));
          column.localToWorld(tip.set(bend.value.x,-1,bend.value.y));
          const upper = root.name==='upper-field';
          const targetY = !upper ? FLOOR_Y : nearShelf ? dock.pos[1] : 0;
          out.error = Math.max(out.error,Math.abs(contact.y-targetY),
            Math.abs(edge.y-contact.y),tip.distanceTo(contact));
          local.copy(contact).project(app.camera);
          if (local.y < -.83 || Math.abs(local.x) > .95) out.offscreen++;
          const radius = pad.getWorldScale(local).x;
          // Neither impact should hang in space or extend through the cabinet.
          if (nearShelf) {
            if (upper) onShelf += light.value;
            else {
              sight.origin.copy(contact);
              sight.direction.subVectors(app.camera.position,contact).normalize();
              if (sight.intersectsBox(s.table)) throw Error('bench hides the floor below the shelf');
            }
            const front = r.shelf.worldToLocal(local.copy(contact)).z;
            const clearance = (SHELF.depth/2-front)*(upper ? 1 : -1);
            out.error = Math.max(out.error,radius-clearance);
          } else {
            if (upper) onDesk += light.value;
            if (x < 0 && z > 4) {
              const clearance = upper ? 5.4-contact.z : contact.z-5.4;
              out.error = Math.max(out.error,radius-clearance);
            }
          }
        }
        const rs = bot.userData.state;
        out.error = Math.max(out.error,Math.abs(power-(rs.charge ?? rs.lev)));
        // Signed share goes from -1 on the shelf through 0 on the floor
        // to +1 on the desk. A snap or a reversal should fail either trip.
        const share = (onDesk-onShelf)/power;
        if (share<-.05 && share>-.95) shelfOverlap++;
        if (share>.05 && share<.95) deskOverlap++;
        const step = (share-previous)*(dir ? -1 : 1);
        if (step < -.001) throw Error('field reversed while crossing the lip');
        maxStep = Math.max(maxStep,step);
        previous = share;
      }
      out.trips.push([floor,desk,shelf,inFront,shots.length-start,shots[start],app.camera.position.toArray(),
        shelfOverlap,deskOverlap,maxStep,previous]);
      tr.t0 = t0-tr.T-1;
      r.frame();
    }
    """)
    assert result['error'] < .02 and result['offscreen'] == 0, result
    for direction, trip in enumerate(result['trips']):
        floor, desk, shelf, in_front, count, shot, end, bay_steps, desk_steps, max_step, final_share = trip
        assert min(bay_steps, desk_steps) >= 14 and max_step < .09, trip
        assert final_share == 1 - 2*direction
        assert min(floor, desk, shelf, in_front) > 0
        assert count == 1
        assert 26 < shot[0][2] < 30 and shot[1][1] < 2
        assert end == shot[0]


@pytest.mark.skipif(not harness.available(), reason='needs node and three')
def test_quentin_forks_are_anchored_and_share_the_strike_clock():
    result = harness.run('paul_trap', """
    const S = await import(SHARED_DIR+'robot_shelf.js');
    const bot = S.buildShelfRobot('quadBot');
    const [floor,upper] = bot.getObjectsByProperty('name','rf-arcs');
    const {position,channel,uv} = floor.geometry.attributes;
    const stems = new Set(), tips = new Set();
    out.forks = 0;
    for (let i=0;i<position.count;i++) {
      if (uv.getX(i)<0) continue;  // Each ribbon has two vertices per point.
      const pole = channel.getX(i);
      const key = [pole,position.getX(i),position.getY(i),position.getZ(i)].join(',');
      if (channel.getY(i)===0) {
        stems.add(key);
        if (position.getY(i)===-1) tips.add(pole);
      } else if (uv.getY(i)===0) {
        if (!stems.has(key)) throw Error('fork detached from parent bolt');
        out.forks++;
      }
    }
    out.tips = tips.size;
    out.shared = floor.geometry===upper.geometry;
    bot.userData.state.charge = 1;
    for (const t of [.1,.45,1.3]) {
      bot.userData.tick(t);
      if ([floor,upper].some(arc => arc.material.uniforms.seconds.value!==t))
        throw Error('strike clocks drifted');
    }
    bot.userData.state.charge = 0;
    bot.userData.tick(2);
    out.off = !bot.userData.levitation.visible;
    """, scene=False)
    assert result['tips'] == 4 and result['forks'] >= 4
    assert result['shared'] and result['off']
