// Per-component normal-force slope CNα and CP from OpenRocket's Barrowman calculator (headless).
// Run: java -Djava.awt.headless=true -cp ~/OpenRocket/jar/OpenRocket-24.12.jar scripts/openrocket/Aero.java lyskamm.ork [mach=0.1,0.39] [aoa_deg=1]
// (OpenRocket stores CNα as the weight of the CP coordinate.)
// Output: one line per component: name, CNα (1/rad, ref. area = body cross-section), CP x from the nose tip (mm, .ork frame),
//         CN at the given AoA, drag coefficient CD and its pressure / base / friction parts.
import info.openrocket.core.file.GeneralRocketLoader;
import info.openrocket.core.document.*;
import info.openrocket.core.startup.Application;
import info.openrocket.core.plugin.PluginModule;
import info.openrocket.swing.startup.GuiModule;
import info.openrocket.core.aerodynamics.*;
import info.openrocket.core.logging.WarningSet;
import info.openrocket.core.rocketcomponent.*;
import com.google.inject.*;
import java.io.*;
import java.util.*;
public class Aero {
  public static void main(String[] a) throws Exception {
    GuiModule g = new GuiModule();
    Application.setInjector(Guice.createInjector(g, new PluginModule())); g.startLoader();
    OpenRocketDocument d = new GeneralRocketLoader(new File(a[0])).load();
    Rocket r = d.getRocket();
    FlightConfiguration fc = r.getSelectedConfiguration();
    String[] machs = (a.length>1 ? a[1] : "0.1,0.39").split(",");
    double aoa = Math.toRadians(a.length>2 ? Double.parseDouble(a[2]) : 1.0);
    BarrowmanCalculator calc = new BarrowmanCalculator();
    for (String ms : machs) {
      FlightConditions cond = new FlightConditions(fc);
      cond.setMach(Double.parseDouble(ms)); cond.setAOA(aoa);
      WarningSet w = new WarningSet();
      Map<RocketComponent, AerodynamicForces> m = calc.getForceAnalysis(fc, cond, w);
      System.out.printf("mach %s aoa %.1f deg refArea %.6f m2%n", ms, Math.toDegrees(aoa), cond.getRefArea());
      for (var e : m.entrySet()) {
        AerodynamicForces f = e.getValue();
        System.out.printf("  %-28s CNa %8.4f  CP %8.1f mm  CN %8.5f  CD %7.4f (press %7.4f base %7.4f fric %7.4f)%n", e.getKey().getName(), f.getCP().weight, f.getCP().x*1000, f.getCN(), f.getCD(), f.getPressureCD(), f.getBaseCD(), f.getFrictionCD());
      }
    }
    System.exit(0);
  }
}
