"""Check the actual six lab scenes, including the parts of the journey inside the bays."""
import pytest
import web_scene_harness as harness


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
        const route = S.planRoute(kind, from, to, solids, size);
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
    const create = document.createElement;
    document.createElement = tag => {
      const e = create(tag);
      e.style.setProperty = noop;
      e.dataset = {};
      return e;
    };
    document.body.style.setProperty = noop;
    const r = R.attach({key:LAB, sceneApp:app, botPreview:true, workspace:{onRender:noop}});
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
