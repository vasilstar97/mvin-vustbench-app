import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Alert, Button, Divider, Drawer, Flex, Grid, Layout, Menu, Segmented, Space, Spin, Tabs, Typography } from 'antd';
import { AppstoreOutlined, BarChartOutlined, DashboardOutlined, EnvironmentOutlined, LogoutOutlined, TableOutlined } from '@ant-design/icons';
import CityMap from './CityMap';
import IndicatorPanel from './IndicatorPanel';
import ScenarioCriteriaPanel, { axisLabels, BlockCriteria, ScenarioScore, type SupportView } from './ScenarioCriteriaPanel';
import ScenarioPanel, { BuildingComparison } from './ScenarioPanel';
import TerritoryPanel from './TerritoryPanel';
import { cityIndicators, profileInputs, provisionCascade, scenarioIndicators, scenarioMapStyle, scenarioOverlay } from './indicatorCatalog';
import { api, errorMessage, isAbort, scenarioStates } from './api';
import type { BlockDetail, City, CityIndicators, Indicator, ScenarioBaseline, ScenarioMap, ScenarioResult, ScenarioState, ServiceState } from './api';

const sidebarWidth = 'clamp(530px, 46vw, 710px)';

export function AppHeader({city=false, scenario, children}: {
  city?: boolean; scenario?: string; children?: React.ReactNode
}) {
  return <Layout.Header className="app-header">
    <Flex align="center" gap="small" className="workspace-title">
      <EnvironmentOutlined style={{fontSize:22,color:'#1677ff'}}/>
      <Typography.Title level={4} className="brand">VUStBench</Typography.Title>
      <Divider className="header-city" orientation="vertical"/>
      <Typography.Text className="header-city" ellipsis strong={!!scenario}>
        {scenario ?? 'Оценка развития территорий'}
      </Typography.Text>
    </Flex>
    <Space>
      {children}
      <Menu mode="horizontal" selectedKeys={[city ? 'city' : 'experiments']} disabledOverflow
        items={[
          { key:'experiments', label:<a href="#">Эксперименты</a> },
          { key:'city', label:<a href="#city">Сценарии и показатели</a> },
        ]}/>
    </Space>
  </Layout.Header>;
}

export default function App() {
  const screens=Grid.useBreakpoint();
  const mobile=!screens.lg;
  const [drawerOpen,setDrawerOpen]=useState(false);
  const [city,setCity]=useState<City>();
  const [catalog,setCatalog]=useState<CityIndicators>({items:[]});
  const indicators=useMemo(()=>cityIndicators(catalog),[catalog]);
  const [criterionLayer,setCriterionLayer]=useState<string>();
  const criteriaSection=useRef<HTMLElement>(null);
  const [activeTab,setActiveTab]=useState('territory');
  const [scenarioBaseline,setScenarioBaseline]=useState<ScenarioBaseline>();
  const [scenarioResult,setScenarioResult]=useState<ScenarioResult>();
  const [retry,setRetry]=useState(0);
  const [blockId,setBlockId]=useState<string>();
  const [groupId,setGroupId]=useState('');
  const [supportView,setSupportView]=useState<SupportView>('all');
  const [serviceId,setServiceId]=useState<string>();
  const [serviceState,setServiceState]=useState<ServiceState>('scenario');
  const serviceLayer=activeTab==='criteria' && serviceId ? scenarioResult?.layers.find(layer=>layer.id===serviceId) : undefined;
  const economicLayer=blockId && activeTab==='criteria' ? criterionLayer : undefined;
  const changeLayer=!serviceLayer && !economicLayer && supportView!=='risk';
  const [block,setBlock]=useState<BlockDetail>();
  const [blockError,setBlockError]=useState<string>();
  const detail=block?.block_id===blockId && block?.run_id===scenarioResult?.id ? block : undefined;
  useEffect(()=>{
    if(!scenarioResult?.block_ids || !blockId)return;
    const controller=new AbortController();
    setBlockError(undefined);
    api.blockDetail(scenarioResult.id,blockId,controller.signal).then(data=>{
      if(controller.signal.aborted)return;
      setBlock(data);
    }).catch(reason=>{if(!controller.signal.aborted)setBlockError(errorMessage(reason));});
    return ()=>controller.abort();
  },[scenarioResult,blockId,retry]);
  const [pending,setPending]=useState(false);
  const selectModel=useCallback((model:ScenarioBaseline)=>{
    setScenarioBaseline(model);
    setScenarioResult(undefined);
    setScenarioIndicatorId(undefined);
    setCriterionLayer(undefined);
    setScenarioState('scenario');
  },[]);
  const [scenarioState,setScenarioState]=useState<ScenarioState>('scenario');
  const [scenarioIndicatorId,setScenarioIndicatorId]=useState<string>();
  const [selectedId,setSelectedId]=useState<string>();
  const [error,setError]=useState<string>();
  const scrollBody=useRef<HTMLDivElement>(null);
  const selected=indicators.find(item=>item.id===selectedId);
  const showingScenario=!!scenarioResult;
  const previewCity=useMemo<City | undefined>(()=>scenarioBaseline && ({
    name: scenarioBaseline.name, bounds: scenarioBaseline.bounds,
    building_count:0, blocks_count:0, population:0, data_version:scenarioBaseline.id,
  }),[scenarioBaseline]);
  const otherModel=scenarioBaseline && scenarioBaseline.id!=='city';
  const preview=!scenarioResult && (activeTab==='territory' || otherModel) && scenarioBaseline;
  const profileAxis=typeof supportView==='number' ? supportView : undefined;
  const displayedScenarioIndicators=useMemo(()=>{
    if(!scenarioResult)return [];
    if(!scenarioResult.scopes)return scenarioIndicators(scenarioResult,catalog,scenarioState);
    const inputs=detail ? profileInputs(detail,groupId,profileAxis).filter(item=>item.service) : [];
    return scenarioIndicators({...scenarioResult,indicators:inputs},catalog,scenarioState);
  },[scenarioResult,catalog,scenarioState,detail,groupId,profileAxis]);
  const selectedScenario=displayedScenarioIndicators.find(row=>row.map?.available && row.id===scenarioIndicatorId)
    ?? displayedScenarioIndicators.find(row=>row.map?.available && row.id==='fsi')
    ?? displayedScenarioIndicators.find(row=>row.map?.available);
  const socialLayer = changeLayer ? (groupId ? 'change:'+groupId : 'support_change')
    : (groupId ? 'risk:'+groupId : 'social_damage');
  const activeLayerId=activeTab==='indicators' ? selectedScenario?.layer_id : activeTab==='criteria'
    ? (serviceLayer?.id ?? criterionLayer ?? (blockId ? socialLayer : undefined)) : undefined;
  const activeLayer=scenarioResult?.layers.find(layer=>layer.id===activeLayerId);
  const supportLayer=!!blockId && activeTab==='criteria' && changeLayer;
  const axis=supportLayer ? profileAxis : undefined;
  const supportGroup=detail?.groups.find(group=>group.id===groupId)?.name;
  const investmentDelta=activeTab==='criteria' && activeLayerId==='land_value';
  const mapState = serviceLayer ? serviceState : activeTab==='indicators' ? scenarioState : investmentDelta ? 'delta' : 'scenario';
  const landBounds=economicLayer ? scenarioResult?.capitalization?.bounds : undefined;
  const bounds=landBounds ?? scenarioResult?.scopes?.assessment?.bounds ?? scenarioResult?.scopes?.project?.bounds ?? activeLayer?.bounds ?? scenarioResult?.building_layers?.bounds;
  const resultCity=useMemo(()=>scenarioResult && bounds
    ? {...scenarioResult.city, bounds} : scenarioResult?.city,[scenarioResult,bounds]);
  const mapCity=preview ? previewCity : resultCity ?? city;
  const mapIndicator: Indicator | undefined = preview ? undefined : scenarioResult
    ? activeLayer && {
      id:activeLayer.id, name:supportLayer
        ? (axis==null?'Изменение поддержки желаемого образа жизни':'Изменение поддержки · '+axisLabels[axis])
          +(supportGroup?' · '+supportGroup:'')
        : investmentDelta ? 'Изменение стоимости земли' : activeLayer.name, number:'', groups:[], unit:activeLayer.unit,
      precision:activeLayer.precision ?? 3, scale:1, status:'ready', value:null,
      is_pilot:displayedScenarioIndicators.some(row=>row.layer_id===activeLayer.id && row.is_pilot)
        || scenarioResult.criteria.some(group=>group.layer_id===activeLayer.id && group.damage_estimate),
      is_synthetic:scenarioResult.is_synthetic, map:scenarioMapStyle(activeLayer,mapState), run_id:null,
    }
    : selected;
  const scenarioMap: ScenarioMap | undefined = preview ? {
    kind:'baseline', baselineId:preview.id,
  } : scenarioResult ? {
    kind:'result', resultId:scenarioResult.id, buildings:scenarioResult.building_layers, blocks:scenarioResult.passport.blocks,
    blockId,
    projectBounds:scenarioResult.scopes?.project?.bounds, cityBounds:scenarioResult.scopes?.city?.bounds,
    riskLayer:!!blockId && activeTab==='criteria' && !changeLayer && !serviceLayer && economicLayer!=='land_change_pct',
    changeLayer:supportLayer || economicLayer==='land_change_pct',
    nearbyBuildings:scenarioResult.building_states?.includes('scenario'),
    service:serviceLayer && {
      providers:serviceLayer.providers,
      input:detail?.indicators.find(item=>item.id===serviceLayer.id),
      state:serviceState,onState:setServiceState,onClose:()=>setServiceId(undefined),
    },
    axis,
    overlay:scenarioOverlay(scenarioResult, activeLayer?.id),
    cascade:!!activeLayer && provisionCascade(scenarioResult, activeLayer.id, mapState),
    values:activeLayer && scenarioResult.block_layers[activeLayer.id], state:mapState,
  } : undefined;

  useEffect(()=>{
    if(showingScenario)return;
    const controller=new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    let hasCity=false;
    const update=async()=>{
      try {
        let result;
        if(!hasCity) {
          const [cityData,indicatorData]=await Promise.all([
            api.city(controller.signal),api.indicators(controller.signal),
          ]);
          if(controller.signal.aborted)return;
          setCity(cityData);
          hasCity=true;
          result=indicatorData;
        } else {
          result=await api.indicators(controller.signal);
        }
        if(controller.signal.aborted)return;
        setCatalog(result);
        const available=cityIndicators(result);
        setSelectedId(previous=>{
          if(available.some(item=>item.id===previous && item.map?.available))return previous;
          return available.find(item=>item.map?.available)?.id;
        });
        setError(undefined);
      } catch(reason) {
        if(!isAbort(reason))setError(errorMessage(reason));
      } finally {
        if(!controller.signal.aborted)timer=setTimeout(update,5000);
      }
    };
    void update();
    return()=>{controller.abort();clearTimeout(timer);};
  },[retry,showingScenario]);

  const choose=(item: Indicator)=>{
    if(!item.map?.available)return;
    setSelectedId(item.id);
  };
  const resetScroll=()=>scrollBody.current?.scrollTo({top:0});
  const openScenario=(next?: ScenarioResult)=>{
    if(next?.id!==scenarioResult?.id) {
      setScenarioState(next?.scopes?.assessment?'delta':'scenario');
      setBlockId(next?.scopes ? 'scope:project' : next?.block_ids ? next.passport.block_ids[0] : undefined);
      setSupportView(next?.scopes?'all':'risk');
      setServiceId(undefined);
      setBlock(undefined);
      setBlockError(undefined);
      setGroupId('');
      setCriterionLayer(next?.block_ids ? undefined : next?.layers.find(item=>item.id===criterionLayer)?.id);
      if (!next) setScenarioIndicatorId(undefined);
      setScenarioResult(next);
    }
    setActiveTab(next ? 'criteria' : 'territory');
    resetScroll();
  };
  const panel=<div className="sidebar-content">
    <Tabs className="sidebar-tabs" activeKey={activeTab} onChange={key=>{setActiveTab(key);resetScroll();}}
      items={[
        showingScenario ? {key:'criteria',label:'Критерии',icon:<DashboardOutlined/>}
          : {key:'territory',label:'Сценарии',icon:<AppstoreOutlined/>},
        {key:'indicators',label:'Показатели',icon:<TableOutlined/>}]} />
    <div ref={scrollBody} className="sidebar-scroll" aria-label="Содержимое вкладки">
      {blockId && scenarioResult && <div className="block-chooser">
        {activeTab==='criteria' && <ScenarioScore result={scenarioResult} detail={detail}/>}
        {blockError && <Alert type="error" title={blockError} action={<Button onClick={()=>setRetry(r=>r+1)}>Повторить</Button>} />}
        {!detail && !blockError && <Spin size="small"/>}
      </div>}
      <div hidden={activeTab!=='indicators'}>
        {scenarioResult ? <Space orientation="vertical" className="full-width" size="middle">
          {scenarioResult.scopes?.assessment && <Typography.Title level={5} style={{margin:0}}>Сервисы проектного участка</Typography.Title>}
          {(supportGroup || profileAxis!=null) && <Flex align="center" justify="space-between" gap="small">
            <Typography.Text strong>{[supportGroup,profileAxis!=null && axisLabels[profileAxis]].filter(Boolean).join(' · ')}</Typography.Text>
            <Button size="small" onClick={()=>{setGroupId('');setSupportView('all');setServiceId(undefined);}}>Все сервисы</Button>
          </Flex>}
          <Segmented block aria-label="Состояние территории" options={scenarioStates} value={scenarioState} onChange={setScenarioState} />
          <IndicatorPanel items={displayedScenarioIndicators} mobile={mobile}
            grouping={catalog.assessment_groups}
            typology={scenarioResult.typology} state={scenarioState} selectedId={selectedScenario?.id}
            onSelect={item=>{if(item.map?.available){setScenarioIndicatorId(item.id);if(mobile)setDrawerOpen(false);}}} />
          {!blockId && <BuildingComparison result={scenarioResult} onOpenMap={mobile ? ()=>setDrawerOpen(false) : undefined} />}
        </Space> : otherModel && <Typography.Text type="secondary">Для этой модели нет готового сценария.</Typography.Text>}
        <div hidden={showingScenario || !!otherModel}>
          <IndicatorPanel items={indicators} grouping={catalog.assessment_groups} typology={catalog.typology} selectedId={selectedId} onSelect={choose} mobile={mobile} />
        </div>
      </div>
      {!scenarioResult && <div hidden={activeTab!=='territory'}>
        <Space orientation="vertical" size="middle" className="full-width">
          <TerritoryPanel baseline={scenarioBaseline} onBaseline={selectModel} indicators={indicators} disabled={pending} />
          {scenarioBaseline && <ScenarioPanel key={scenarioBaseline.id} baseline={scenarioBaseline}
            pending={pending} onPending={setPending} onResult={openScenario} />}
        </Space>
      </div>}
      <div hidden={activeTab!=='criteria'}>
        <Space orientation="vertical" size="middle" className="full-width">
          {scenarioResult && <section ref={criteriaSection} aria-label="Критерии">
            {blockId ? detail && <BlockCriteria result={scenarioResult} detail={detail} groupId={groupId}
              selectedInput={serviceId} supportView={supportView}
              economicLayer={economicLayer}
              onEconomicLayer={id=>{setCriterionLayer(id);setServiceId(undefined);}}
              onGroup={id=>{setGroupId(id);setServiceId(undefined);setCriterionLayer(undefined);}}
              onSupportView={view=>{setSupportView(view);setServiceId(undefined);setCriterionLayer(undefined);}}
              onLayer={mobile ? ()=>setDrawerOpen(false) : undefined}
              onInput={id=>{
                setCriterionLayer(undefined);
                setServiceId(current=>current===id?undefined:id);
                setServiceState('scenario');
                if(mobile)setDrawerOpen(false);
              }} />
              : <ScenarioCriteriaPanel result={scenarioResult}
              layerId={criterionLayer} onLayer={setCriterionLayer}
              onNavigate={()=>requestAnimationFrame(()=>criteriaSection.current?.scrollIntoView({block:'start'}))} />}
          </section>}
        </Space>
      </div>
    </div>
  </div>;

  return <Layout className="app-layout">
    <AppHeader city scenario={scenarioResult?.name}>
        {showingScenario && <Button type="text" icon={<LogoutOutlined/>} disabled={pending}
          aria-label="Выйти из сценария" onClick={()=>openScenario()}>{mobile?null:'Выйти из сценария'}</Button>}
        {mobile && <Button type="primary" icon={<BarChartOutlined />} aria-label={showingScenario?'Оценка':'Сценарии'} onClick={()=>setDrawerOpen(true)}/>}
    </AppHeader>
    {error && !scenarioMap && <Alert type="error" title={error} action={<Button size="small" onClick={()=>setRetry(value=>value+1)}>Повторить</Button>} />}
    <Layout className="app-body">
      <Layout.Content className="map-content">
        {mapCity ? <CityMap city={mapCity} indicator={mapIndicator} scenario={scenarioMap} />
          : !error && <div className="initial-state"><Spin /></div>}
      </Layout.Content>
      {!mobile && <Layout.Sider width={activeTab==='territory'?415:sidebarWidth} theme="light" className="app-sidebar">{panel}</Layout.Sider>}
      {mobile && <Drawer forceRender title={scenarioResult?.name ?? "Оценка территории"} placement="right" open={drawerOpen} onClose={()=>setDrawerOpen(false)}
        size="min(100vw, 630px)" className="mobile-sidebar">{panel}</Drawer>}
    </Layout>
  </Layout>;
}
