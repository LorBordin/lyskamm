// F35/G115 flight check with OpenRocket 24.12 (headless).
// Run: java -Djava.awt.headless=true -cp ~/OpenRocket/jar/OpenRocket-24.12.jar scripts/openrocket/Sim.java lyskamm.ork scripts/motor_data/TSP_F35.eng [rod_m=2.0] [adapter_g=0] [delays: plugged | 4,6,8] [extras_g=0,150,200,250] [nose_ballast_g=0] [chute_delays_s=0]
// Second line per run = flight loads: peak axial acceleration, max dynamic pressure q, max Mach, burnout, CG/CP.
// Parachute deployment follows the .ork (currently: at apogee, by the altimeter); chute_delays_s adds a delay after
// apogee (late deployment). Third line per run = recovery: speed at apogee (horizontal), speed and height at deployment.
// Uses system Java (>=17) source launcher. Adds an extra mass in the lower e-bay tube to bracket the unknown masses.
import info.openrocket.core.file.GeneralRocketLoader;
import info.openrocket.core.document.*;
import info.openrocket.core.startup.Application;
import info.openrocket.core.plugin.PluginModule;
import info.openrocket.swing.startup.GuiModule;
import info.openrocket.core.file.motor.RASPMotorLoader;
import info.openrocket.core.motor.*;
import info.openrocket.core.rocketcomponent.*;
import info.openrocket.core.simulation.*;
import com.google.inject.*;
import java.io.*;
import java.util.*;
public class Sim {
  public static void main(String[] a) throws Exception {
    GuiModule g = new GuiModule();
    Application.setInjector(Guice.createInjector(g, new PluginModule())); g.startLoader();
    String ork=a[0], eng=a[1];
    var builders = new RASPMotorLoader().load(new FileInputStream(eng), eng);
    Motor motor = builders.get(0).build();
    System.out.printf("motor %s Ø%.0f len %.0f total impulse %.1f Ns, launch mass %.0f g%n", motor.getDesignation(), motor.getDiameter()*1000, motor.getLength()*1000, motor.getTotalImpulseEstimate(), motor.getLaunchMass()*1000);
    double[] extra = Arrays.stream((a.length>5 ? a[5] : "0,150,200,250").split(",")).mapToDouble(Double::parseDouble).toArray();
    double nose = a.length>6 ? Double.parseDouble(a[6]) : 0.0;
    double[] chuteDelays = Arrays.stream((a.length>7 ? a[7] : "0").split(",")).mapToDouble(Double::parseDouble).toArray();
    String[] delays = (a.length>4 ? a[4] : "plugged").split(","); // "plugged" = no ejection charge (altimeter deployment)
    double rod = a.length>2 ? Double.parseDouble(a[2]) : 2.0; double adapter = a.length>3 ? Double.parseDouble(a[3]) : 0.0;
    for (double ex : extra) for (String dl : delays) for (double cdl : chuteDelays) {
      OpenRocketDocument d = new GeneralRocketLoader(new File(ork)).load();
      Rocket r = d.getRocket();
      InnerTube mount=null; BodyTube ebay=null;
      for (RocketComponent c : r) { if (c instanceof InnerTube) mount=(InnerTube)c; if ("E-bay tube (lower)".equals(c.getName())) ebay=(BodyTube)c; }
      if (ex>0) { MassComponent m = new MassComponent(); m.setName("missing mass"); m.setComponentMass(ex/1000); m.setLength(0.05); ebay.addChild(m); }
      if (nose>0) { NoseCone nc=null; for (RocketComponent c : r) if (c instanceof NoseCone) nc=(NoseCone)c; MassComponent b = new MassComponent(); b.setName("nose ballast"); b.setComponentMass(nose/1000); b.setLength(0.03); b.setAxialMethod(info.openrocket.core.rocketcomponent.position.AxialMethod.BOTTOM); b.setAxialOffset(-0.01); nc.addChild(b); }
      if (adapter>0) { MassComponent ad = new MassComponent(); ad.setName("F35 adapter"); ad.setComponentMass(adapter/1000); ad.setLength(0.095); ad.setAxialMethod(info.openrocket.core.rocketcomponent.position.AxialMethod.BOTTOM); ad.setAxialOffset(0.0415); mount.addChild(ad); }
      FlightConfigurationId fcid = new FlightConfigurationId(); FlightConfiguration fc = new FlightConfiguration(r, fcid); r.setFlightConfiguration(fcid, fc); r.setSelectedConfiguration(fcid);
      MotorConfiguration mc = new MotorConfiguration(mount, fc.getId());
      mc.setMotor(motor); mc.setEjectionDelay(dl.equals("plugged") ? Motor.PLUGGED_DELAY : Double.parseDouble(dl));
      mount.setMotorMount(true); mount.setMotorConfig(mc, fc.getId());
      fc.update();
      for (RocketComponent c : r) if (c instanceof RecoveryDevice) ((RecoveryDevice)c).getDeploymentConfigurations().get(fc.getId()).setDeployDelay(cdl);
      Simulation sim = new Simulation(d, r);
      sim.setFlightConfigurationId(fc.getId());
      sim.getOptions().setLaunchRodLength(rod);
      sim.simulate();
      FlightData fd = sim.getSimulatedData();
      var br = fd.getBranch(0);
      List<Double> t = br.get(FlightDataType.TYPE_TIME), st = br.get(FlightDataType.TYPE_STABILITY), v=br.get(FlightDataType.TYPE_VELOCITY_TOTAL), h=br.get(FlightDataType.TYPE_ALTITUDE), mass=br.get(FlightDataType.TYPE_MASS);
      double stRod=Double.NaN, stMin=99;
      // stability at first time v >= rod velocity, and min during motor burn
      for (int i=0;i<t.size();i++){ Double s=st.get(i); if (s==null||s.isNaN()) continue; if (Double.isNaN(stRod) && v.get(i)>=fd.getLaunchRodVelocity()*0.999) stRod=s; if (t.get(i)<motor.getBurnTimeEstimate() && v.get(i)>5) stMin=Math.min(stMin,s); }
      System.out.printf("extra %3.0f g | liftoff %4.0f g | delay %s | rod-exit %4.1f m/s | stab@rod %.2f cal, min(burn) %.2f | apogee %5.1f m @ %4.1f s | vmax %5.1f m/s | v@deploy %5.1f m/s | descent %4.1f m/s | optimum delay %4.1f s | warnings %s%n",
        ex, mass.get(0)*1000, dl, fd.getLaunchRodVelocity(), stRod, stMin, fd.getMaxAltitude(), fd.getTimeToApogee(), fd.getMaxVelocity(), fd.getDeploymentVelocity(), fd.getGroundHitVelocity(), br.getOptimumDelay(), fd.getWarningSet());
      List<Double> acc=br.get(FlightDataType.TYPE_ACCELERATION_TOTAL), mach=br.get(FlightDataType.TYPE_MACH_NUMBER), pr=br.get(FlightDataType.TYPE_AIR_PRESSURE), tk=br.get(FlightDataType.TYPE_AIR_TEMPERATURE), drag=br.get(FlightDataType.TYPE_DRAG_FORCE), thr=br.get(FlightDataType.TYPE_THRUST_FORCE), cg=br.get(FlightDataType.TYPE_CG_LOCATION), cp=br.get(FlightDataType.TYPE_CP_LOCATION);
      double aMax=0,taMax=0,qMax=0,tq=0,vq=0,mMax=0,dMax=0,tBo=0,vBo=0,hBo=0;
      for (int i=0;i<t.size();i++){ double ti=t.get(i); if (ti>fd.getTimeToApogee()) break;
        if (acc.get(i)>aMax){aMax=acc.get(i);taMax=ti;}
        double q=0.5*pr.get(i)/(287.05*tk.get(i))*v.get(i)*v.get(i); if(q>qMax){qMax=q;tq=ti;vq=v.get(i);}
        mMax=Math.max(mMax,mach.get(i)); dMax=Math.max(dMax,drag.get(i)); if (thr.get(i)>0.5){tBo=ti;vBo=v.get(i);hBo=h.get(i);} }
      int ir=0; for (int i=0;i<t.size();i++) if (v.get(i)>=fd.getLaunchRodVelocity()*0.999){ir=i;break;}
      System.out.printf("   loads: a_max %5.1f m/s2 (%4.1f g) @ %.2f s | q_max %5.0f Pa @ %.2f s (v %5.1f) | Mach_max %.3f | drag_max %4.1f N | burnout %.2f s v %5.1f m/s h %5.1f m | CG %.0f / CP %.0f mm @rail | mass burnout %4.0f g%n",
        aMax, aMax/9.80665, taMax, qMax, tq, vq, mMax, dMax, tBo, vBo, hBo, cg.get(ir)*1000, cp.get(ir)*1000, mass.get(Math.min(t.size()-1, t.indexOf(t.stream().filter(x->x>motor.getBurnTimeEstimate()).findFirst().orElse(t.get(t.size()-1)))))*1000);
      List<Double> vxy=br.get(FlightDataType.TYPE_VELOCITY_XY), vz=br.get(FlightDataType.TYPE_VELOCITY_Z);
      int ia=0; for (int i=0;i<t.size();i++) if (t.get(i)<=fd.getTimeToApogee()) ia=i;
      double tDep=Double.NaN, hDep=Double.NaN, vDep=Double.NaN, vzDep=Double.NaN;
      for (var ev : br.getEvents()) if (ev.getType()==info.openrocket.core.simulation.FlightEvent.Type.RECOVERY_DEVICE_DEPLOYMENT && Double.isNaN(tDep)) tDep=ev.getTime();
      for (int i=0;i<t.size();i++) if (!Double.isNaN(tDep) && t.get(i)<=tDep){hDep=h.get(i);vDep=v.get(i);vzDep=vz.get(i);}
      System.out.printf("   recovery: chute delay %.1f s | apogee v %4.1f m/s (horizontal %4.1f) | deploy @ %.2f s, h %5.1f m (%.1f m below apogee), v %4.1f m/s (vertical %5.1f)%n",
        cdl, v.get(ia), vxy.get(ia), tDep, hDep, fd.getMaxAltitude()-hDep, vDep, vzDep);
    }
    System.exit(0);
  }
}
