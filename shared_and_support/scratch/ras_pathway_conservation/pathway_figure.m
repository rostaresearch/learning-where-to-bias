function pathway_figure()
% Ras phosphate-release pathway conservation.
% 2-CV policy (Mg-P + Mg-shell CV2) vs a 1-CV ablation (same policy, Mg-shell
% hill amplitude forced to 0), SAME env, paired seeds.
here = fileparts(mfilename('fullpath'));
d2 = fullfile(here,'ras_pathway');
d1 = fullfile(here,'ras_pathway','cv1only');

E2 = readmatrix(fullfile(d2,'pathway_envelopes.csv'),'NumHeaderLines',1);
E1 = readmatrix(fullfile(d1,'pathway_envelopes.csv'),'NumHeaderLines',1);
V2 = readmatrix(fullfile(d2,'pathway_events.csv'),'NumHeaderLines',1);
V1 = readmatrix(fullfile(d1,'pathway_events.csv'),'NumHeaderLines',1);
% envelope cols: 1 s |2 mcv1 3 scv1|4 mcv2 5 scv2|6 mcn 7 scn|8 mthr 9 sthr|10 mo2b 11 so2b|12 mser 13 sser
s2=E2(:,1); s1=E1(:,1);
c2=[0.00 0.45 0.70];    % 2-CV  (blue)
c1=[0.85 0.33 0.10];    % 1-CV  (vermillion)
A=' (Angstrom)';

fig=figure('Color','w','Position',[80 80 1180 880]);
tiledlayout(2,2,'Padding','compact','TileSpacing','compact');

% (a) Mg-P
nexttile; hold on; box on;
band(s2,E2(:,2),E2(:,3),c2); band(s1,E1(:,2),E1(:,3),c1);
h2=plot(s2,E2(:,2),'-','Color',c2,'LineWidth',2.6);
h1=plot(s1,E1(:,2),'-','Color',c1,'LineWidth',2.6);
ylabel(['Mg-P distance' A]); xlabel('reaction progress  s');
title('(a) Phosphate release (CV1)');
legend([h2 h1],{'2-CV  (Mg-P + Mg-shell)','1-CV  (Mg-P only)'}, ...
       'Location','northwest','Box','off','Interpreter','none');
set(gca,'FontSize',13,'LineWidth',1);

% (b) Mg-O3B
nexttile; hold on; box on;
band(s2,E2(:,4),E2(:,5),c2); band(s1,E1(:,4),E1(:,5),c1);
plot(s2,E2(:,4),'-','Color',c2,'LineWidth',2.6);
plot(s1,E1(:,4),'-','Color',c1,'LineWidth',2.6);
ylabel(['Mg-O3B distance' A]); xlabel('reaction progress  s');
title('(b) beta-oxygen release (CV2)'); set(gca,'FontSize',13,'LineWidth',1);

% (c) water CN  -- the punchline
nexttile; hold on; box on;
band(s2,E2(:,6),E2(:,7),c2); band(s1,E1(:,6),E1(:,7),c1);
plot(s2,E2(:,6),'-','Color',c2,'LineWidth',2.6);
plot(s1,E1(:,6),'-','Color',c1,'LineWidth',2.6);
yline(2.8,'--','Color',[.4 .4 .4],'LineWidth',1.3);
ylabel('Mg-water coordination number'); xlabel('reaction progress  s');
title('(c) Shell repair: water entry'); set(gca,'FontSize',13,'LineWidth',1);

% (d) endpoint plane
nexttile; hold on; box on;
h2=scatter(V2(:,7),V2(:,8),60,c2,'filled','MarkerFaceAlpha',.80);
h1=scatter(V1(:,7),V1(:,8),60,c1,'filled','MarkerFaceAlpha',.80);
yline(2.8,'--','Color',[.4 .4 .4],'LineWidth',1.3);
xlabel(['max Mg-P reached' A]); ylabel('max Mg-water CN');
title('(d) Endpoint: product vs partial');
legend([h2 h1],{'2-CV','1-CV'},'Location','northeast','Box','off','Interpreter','none');
set(gca,'FontSize',13,'LineWidth',1);

exportgraphics(fig,fullfile(here,'pathway_conservation.png'),'Resolution',300);
fprintf('wrote %s\n',fullfile(here,'pathway_conservation.png'));
end

function band(x,m,s,c)
x=x(:); m=m(:); s=s(:); ok=~isnan(m)&~isnan(s);
x=x(ok); m=m(ok); s=s(ok);
fill([x;flipud(x)],[m-s;flipud(m+s)],c,'FaceAlpha',0.16,'EdgeColor','none');
end
