import { useEffect, useRef, useState } from 'react';
import {
  Alert,
  Dropdown,
  Tabs,
  Breadcrumb,
  Card,
  Empty,
  Layout,
  Upload,
  Button,
  Checkbox,
  Flex,
  Input,
  Modal,
  Popconfirm,
  Segmented,
  Select,
  Space,
  Table,
  Tag,
  Typography,
} from 'antd';
import { CheckOutlined, DownloadOutlined, UploadOutlined } from '@ant-design/icons';
import { LngLatBounds, Map as LibreMap, NavigationControl } from 'maplibre-gl';
import type { FeatureCollection, Geometry } from 'geojson';
import App, { AppHeader } from './App';

type Layers = Record<string, FeatureCollection>;
type Task = {
  id: string;
  name: string;
  territory: string;
  city: string;
  city_id: string;
  type_name: string;
  profile: string;
  editable: string[];
  fixed: string[];
  description: string;
  boundary: Geometry;
  inputs: Layers;
  schema_url: string;
  inputs_url: string;
};
type Job = {
  revision?: number;
  id: string;
  status: string;
  stage: string;
  created: string;
  violations: number | null;
  error: string;
};
type Row = { task_id: string; attempts: number; latest: Job | null };
type Experiment = {
  id: string;
  name: string;
  description: string | null;
  metadata: object;
  task_ids: string[];
  created: string;
  tasks: Row[];
  active: number;
  completed: number;
  total: number;
};
type Check = {
  code: string;
  message: string;
  objects: string[];
  actual: unknown;
  threshold: unknown;
  unit: string;
  status: string;
  severity: string;
};
type Report = {
  assessment_reason?: string;
  efficiency?: number | null;
  criteria?: { id: string; name: string; value: number | null }[] | null;
  indicators?:
    | {
        pending?: ('baseline' | 'scenario')[];
        id: string;
        name: string;
        unit: string;
        baseline: number | null;
        scenario: number | null;
        delta: number | null;
      }[]
    | null;
  task: Task;
  normalized: Layers;
  checks: Check[];
  existing_checks: Check[];
  restored: { objects: string[]; field: string; value: unknown; source: string }[];
};
type Problem = { layer: string; message: string; path: string[] };
const names: Record<string, string> = {
  zones: 'Зоны',
  buildings: 'Здания',
  services: 'Сервисы',
  roads: 'Дороги',
  boundary: 'Граница',
  parameters: 'Условия',
  preserved: 'Сохраняемые объекты',
  queued: 'В очереди',
  running: 'Расчёт',
  completed: 'Завершено',
  failed: 'Ошибка',
  geometry: 'Геометрия',
  constraints: 'Ограничения',
  indicators: 'Показатели',
  criteria: 'Критерии',
  passed: 'Пройдено',
  not_checked: 'Не проверено',
  not_applicable: 'Неприменимо',
};
const label = (key: string) => names[key] ?? key;
const date = (value: string) => new Date(value).toLocaleString('ru');
const show = (v: unknown) =>
  v == null ? '—' : typeof v === 'number' ? v.toLocaleString('ru') : JSON.stringify(v);
const status = (j: Job | null) =>
  j ? [label(j.status), j.stage && label(j.stage)].filter(Boolean).join(' · ') : 'Ожидает решения';
const progress = (e: Experiment) => e.completed + ' из ' + e.total;

async function request<T>(url: string, method = 'GET', body?: unknown): Promise<T> {
  const response = await fetch(url, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (response.status === 204) return undefined as T;
  const data = await response.json();
  if (!response.ok) {
    if (Array.isArray(data.detail) && data.detail[0]?.layer) throw data.detail;
    throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
  }
  return data;
}

function MapPanel({ areas, layers, focus }: { areas: Geometry[]; layers?: Layers; focus?: string[] }) {
  const host = useRef<HTMLDivElement>(null);
  const map = useRef<LibreMap | null>(null);
  const [ready, setReady] = useState(false);
  useEffect(() => {
    const m = new LibreMap({
      container: host.current!,
      center: [30, 60],
      zoom: 9,
      style: {
        version: 8,
        sources: {
          osm: {
            type: 'raster',
            tiles: ['https://tile.openstreetmap.org/{z}/{x}/{y}.png'],
            tileSize: 256,
            attribution: '© OpenStreetMap contributors',
          },
        },
        layers: [
          {
            id: 'osm',
            type: 'raster',
            source: 'osm',
            paint: { 'raster-saturation': -1, 'raster-opacity': 0.7 },
          },
        ],
      },
    });
    m.addControl(new NavigationControl());
    map.current = m;
    m.on('load', () => setReady(true));
    const observer = new ResizeObserver(() => m.resize());
    observer.observe(host.current!);
    return () => {
      observer.disconnect();
      m.remove();
      map.current = null;
    };
  }, []);
  const snapshot = JSON.stringify({ areas, layers, focus });
  useEffect(() => {
    const m = map.current;
    if (!ready || !m) return;
    const bounds = new LngLatBounds();
    function extend(coords: unknown) {
      if (!Array.isArray(coords)) return;
      if (typeof coords[0] === 'number') bounds.extend([coords[0], coords[1]]);
      else coords.forEach(extend);
    }
    const selected: FeatureCollection = { type: 'FeatureCollection', features: [] };
    const boundary: FeatureCollection = {
      type: 'FeatureCollection',
      features: areas.map((geometry) => ({ type: 'Feature', geometry, properties: {} })),
    };
    const colors: Record<string, string> = {
      zones: '#389e0d',
      roads: '#595959',
      buildings: '#1677ff',
      services: '#722ed1',
      boundary: '#fa8c16',
      highlight: '#cf1322',
    };
    for (const [key, data] of Object.entries(layers ?? {}))
      data.features.forEach((f, i) => {
        if (focus?.some((ref) => ref.replace(/^preserved\//, '') === key + '/' + (f.id ?? i)))
          selected.features.push(f);
      });
    for (const f of selected.features.length ? selected.features : boundary.features)
      if ('coordinates' in f.geometry) extend(f.geometry.coordinates);
    for (const [key, color] of Object.entries(colors)) {
      const data =
        key === 'highlight'
          ? selected
          : key === 'boundary'
            ? boundary
            : (layers?.[key] ?? { type: 'FeatureCollection' as const, features: [] });
      const source = m.getSource<import('maplibre-gl').GeoJSONSource>(key);
      if (source) {
        source.setData(data);
        continue;
      }
      m.addSource(key, { type: 'geojson', data });
      m.addLayer({
        id: key + 'fill',
        source: key,
        type: 'fill',
        filter: ['==', '$type', 'Polygon'],
        paint: { 'fill-color': color, 'fill-opacity': key === 'boundary' ? 0.06 : 0.32 },
      });
      m.addLayer({
        id: key + 'line',
        source: key,
        type: 'line',
        paint: { 'line-color': color, 'line-width': key === 'highlight' ? 5 : 2 },
      });
      m.addLayer({
        id: key + 'point',
        source: key,
        type: 'circle',
        filter: ['==', '$type', 'Point'],
        paint: { 'circle-color': color, 'circle-radius': key === 'highlight' ? 9 : 5 },
      });
    }
    if (!bounds.isEmpty()) m.fitBounds(bounds, { padding: 35, maxZoom: 18, duration: 0 });
  }, [snapshot, ready]);
  return <div ref={host} className="experiment-map" />;
}

function Editor({
  tasks,
  item,
  close,
}: {
  tasks: Task[];
  item: Partial<Experiment>;
  close: (saved?: Experiment) => void;
}) {
  const [name, setName] = useState(item.name ?? '');
  const [description, setDescription] = useState(item.description ?? '');
  const [metadata, setMetadata] = useState(() =>
    Object.entries(item.metadata ?? {}).map(([key, value]) => ({
      id: crypto.randomUUID(),
      key,
      value: typeof value === 'string' ? value : JSON.stringify(value),
      json: typeof value !== 'string',
    })),
  );
  const [ids, setIds] = useState(item.task_ids ?? []);
  const [city, setCity] = useState<string>();
  const [profile, setProfile] = useState<string>();
  const [error, setError] = useState('');
  const locked = item.tasks?.some((r) => r.attempts);
  const filtered = tasks.filter((t) => (!city || t.city_id === city) && (!profile || t.profile === profile));
  async function save() {
    try {
      const entries = metadata.filter((row) => row.key.trim() || row.value);
      if (entries.some((row) => !row.key.trim())) throw new Error('Укажите ключ для каждого значения');
      if (new Set(entries.map((row) => row.key.trim())).size !== entries.length)
        throw new Error('Ключи не должны повторяться');
      const data = {
        name,
        description,
        metadata: Object.fromEntries(
          entries.map((row) => [row.key.trim(), row.json ? JSON.parse(row.value) : row.value]),
        ),
        task_ids: ids,
      };
      close(
        await request<Experiment>(
          item.id ? '/api/experiments/' + item.id : '/api/experiments',
          item.id ? 'PATCH' : 'POST',
          data,
        ),
      );
    } catch (e) {
      setError(String(e));
    }
  }
  return (
    <Modal
      open
      width={1000}
      title={item.id ? 'Редактировать эксперимент' : 'Новый эксперимент'}
      onCancel={() => close()}
      onOk={save}
      okText="Сохранить"
      okButtonProps={{ disabled: !name.trim() || !ids.length }}
    >
      <Flex vertical gap={12}>
        <Input placeholder="Название" value={name} onChange={(e) => setName(e.target.value)} />
        <Input.TextArea
          placeholder="Описание"
          value={description}
          onChange={(e) => setDescription(e.target.value)}
        />
        <Flex align="center" justify="space-between">
          <Typography.Text strong>Метаданные</Typography.Text>
          <Button
            onClick={() =>
              setMetadata([...metadata, { id: crypto.randomUUID(), key: '', value: '', json: false }])
            }
          >
            Добавить поле
          </Button>
        </Flex>
        {metadata.map((row) => {
          const update = (change: Partial<typeof row>) =>
            setMetadata(metadata.map((r) => (r.id === row.id ? { ...r, ...change } : r)));
          return (
            <Flex gap={8} key={row.id}>
              <Input placeholder="Ключ" value={row.key} onChange={(e) => update({ key: e.target.value })} />
              <Input
                placeholder="Значение"
                value={row.value}
                onChange={(e) => update({ value: e.target.value })}
              />
              <Select
                aria-label="Тип значения"
                value={row.json ? 'JSON' : 'Текст'}
                options={[{ value: 'Текст' }, { value: 'JSON' }]}
                onChange={(v) => update({ json: v === 'JSON' })}
              />
              <Button danger onClick={() => setMetadata(metadata.filter((r) => r.id !== row.id))}>
                Удалить
              </Button>
            </Flex>
          );
        })}
        {!locked && (
          <Space wrap>
            <Select
              allowClear
              placeholder="Город"
              style={{ width: 210 }}
              onChange={setCity}
              options={[...new Map(tasks.map((t) => [t.city_id, t.city])).entries()].map(
                ([value, label]) => ({ value, label }),
              )}
            />
            <Select
              allowClear
              placeholder="Тип задачи"
              style={{ width: 210 }}
              onChange={setProfile}
              options={[...new Map(tasks.map((t) => [t.profile, t.type_name])).entries()].map(
                ([value, label]) => ({ value, label }),
              )}
            />
            <Button onClick={() => setIds([...new Set([...ids, ...filtered.map((t) => t.id)])])}>
              Выбрать все ({filtered.length})
            </Button>
            <Button onClick={() => setIds([])}>Очистить</Button>
          </Space>
        )}
        <div className="experiment-grid">
          <Table
            size="small"
            rowKey="id"
            pagination={false}
            scroll={{ y: 310 }}
            dataSource={locked ? filtered.filter((t) => ids.includes(t.id)) : filtered}
            rowSelection={
              locked
                ? undefined
                : {
                    selectedRowKeys: ids,
                    preserveSelectedRowKeys: true,
                    onChange: (keys) => setIds(keys.map(String)),
                  }
            }
            columns={[
              { title: 'Территория', dataIndex: 'territory' },
              { title: 'Тип', dataIndex: 'type_name' },
            ]}
          />
          <MapPanel
            areas={(ids.length ? tasks.filter((t) => ids.includes(t.id)) : filtered).map((t) => t.boundary)}
          />
        </div>
        Выбрано задач: {ids.length}
        {error && <Alert type="error" message={error} />}
      </Flex>
    </Modal>
  );
}

function Trial({
  task,
  experiment,
  refresh,
}: {
  task: Task;
  experiment: string;

  refresh: () => void;
}) {
  const url = '/api/experiments/' + experiment + '/tasks/' + task.id + '/evaluations';
  const [job, setJob] = useState<Job>();
  const [inputs, setInputs] = useState<Layers>({});
  const [links, setLinks] = useState<{ id: string; url: string }[]>([]);
  const [report, setReport] = useState<Report>();
  const [files, setFiles] = useState<Record<string, File>>({});
  const [issues, setIssues] = useState<Problem[]>([]);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [after, setAfter] = useState(false);
  const [hidden, setHidden] = useState<string[]>([]);
  const [focus, setFocus] = useState<string[]>([]);
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    let live = true;
    request<typeof links>(task.inputs_url)
      .then(async (list) => {
        const data = await Promise.all(
          list
            .filter((l) => !['boundary', 'parameters', 'preserved'].includes(l.id))
            .map(async (l) => [l.id, await request(l.url)]),
        );
        if (live) {
          setInputs(Object.fromEntries(data));
          setLinks(list);
        }
      })
      .catch((e) => setError(String(e)));
    return () => {
      live = false;
    };
  }, [task.id]);
  useEffect(() => {
    let live = true,
      timer: number;
    let legacyPoll = 0;
    async function poll() {
      try {
        const list = await request<Job[]>(url);
        if (!live) return;
        const latest = list[0];
        if (latest?.status === 'running' && latest.revision == null) {
          latest.revision = Math.floor(legacyPoll++ / 10);
        }
        setJob(latest);
        if (list.some((j) => ['running', 'queued'].includes(j.status))) timer = window.setTimeout(poll, 1200);
        else {
          refresh();
          timer = window.setTimeout(poll, 10000);
        }
      } catch (e) {
        if (live) setError(String(e));
      }
    }
    void poll();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [url, revision]);
  useEffect(() => {
    setReport(undefined);
    setFocus([]);
    setAfter(false);
  }, [job?.id]);
  useEffect(() => {
    let live = true;
    if (job && (job.status === 'completed' || job.violations != null))
      request<Report>('/api/evaluations/' + job.id + '/result')
        .then((r) => {
          if (live) {
            setReport(r);
            if (!report) setAfter(true);
          }
        })
        .catch((e) => { if (live) setError(String(e)); });
    return () => {
      live = false;
    };
  }, [job?.id, job?.status, job?.violations, job?.revision]);

  const key = useRef(crypto.randomUUID());
  async function submit() {
    setBusy(true);
    setError('');
    setIssues([]);
    try {
      const solution: Record<string, unknown> = {};
      const errors: Problem[] = [];
      for (const layer of task.editable) {
        const file = files[layer];
        if (!file) continue;
        try {
          solution[layer] = JSON.parse(await file.text());
        } catch {
          errors.push({ layer, path: [], message: 'Неверный JSON' });
        }
      }
      if (errors.length) throw errors;
      const result = await request<Job>(url, 'POST', { solution, client_request_id: key.current });
      key.current = crypto.randomUUID();
      setJob(result);
      setFiles({});
      window.history.replaceState(null, '', '#' + experiment + '/' + task.id);
      setRevision((n) => n + 1);
      refresh();
    } catch (e) {
      if (Array.isArray(e)) setIssues(e);
      else setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  const current = report?.task ?? task;
  const before = report?.task.inputs ?? inputs;
  const layers =
    after && report
      ? { ...Object.fromEntries(current.fixed.map((k) => [k, before[k]!])), ...report.normalized }
      : before;
  const active = !!job && ['running', 'queued'].includes(job.status);
  const pending = <Tag color="processing">В процессе</Tag>;
  const indicators = report?.indicators;
  const ready = indicators?.filter(row => !row.pending?.length).length ?? 0;
  const empty = <Empty description={job ? status(job) : 'Загрузите решение'} />;
  const layerKeys = ['zones', 'buildings', 'services', 'roads'];
  const downloads = (spatial: boolean) =>
    links
      .filter((l) => layerKeys.includes(l.id) === spatial)
      .map((l) => ({
        key: l.id,
        label: (
          <a download={l.id + '.json'} href={l.url}>
            {label(l.id)}
          </a>
        ),
      }));
  return (
    <div className="task-columns">
      <Flex vertical gap={12} className="task-left">
        <div className="task-map">
          <Flex vertical gap={8} style={{ height: '100%' }}>
            {report && (
              <Segmented
                options={['Исходное состояние', 'Проект']}
                value={after ? 'Проект' : 'Исходное состояние'}
                onChange={(v) => {
                  setAfter(v === 'Проект');
                  setFocus([]);
                }}
              />
            )}
            <Flex wrap gap={8}>
              {layerKeys
                .filter((k) => layers[k])
                .map((k) => (
                  <Checkbox
                    key={k}
                    checked={!hidden.includes(k)}
                    onChange={(e) =>
                      setHidden(e.target.checked ? hidden.filter((x) => x !== k) : [...hidden, k])
                    }
                  >
                    {label(k)}
                  </Checkbox>
                ))}
            </Flex>
            <MapPanel
              areas={[current.boundary]}
              layers={Object.fromEntries(Object.entries(layers).filter(([k]) => !hidden.includes(k)))}
              focus={focus}
            />
          </Flex>
        </div>
        <Card
          size="small"
          title="Исходные данные"
          extra={
            <Dropdown
              trigger={['click']}
              menu={{
                items: [
                  {
                    type: 'group',
                    key: 'common',
                    label: 'Задание',
                    children: [
                      ...downloads(false),
                      {
                        key: 'schema',
                        label: (
                          <a download="schema.json" href={task.schema_url}>
                            Схема решения
                          </a>
                        ),
                      },
                    ],
                  },
                  { type: 'divider' },
                  { type: 'group', key: 'spatial', label: 'Слои территории', children: downloads(true) },
                ],
              }}
            >
              <Button size="small" icon={<DownloadOutlined />}>
                Скачать
              </Button>
            </Dropdown>
          }
        >
          <Typography.Text>{task.description}</Typography.Text>
        </Card>
        <Card
          size="small"
          title="Решение"
          extra={
            job && (
              <Button
                size="small"
                icon={<DownloadOutlined />}
                download="solution.json"
                href={'/api/evaluations/' + job.id + '/solution'}
              >
                Скачать
              </Button>
            )
          }
        >
          <Flex vertical gap={10}>
            <div className="task-uploads">
              {layerKeys.map((layer) => (
                <Flex vertical key={layer}>
                  <Upload
                    disabled={!task.editable.includes(layer) || busy}
                    key={revision}
                    maxCount={1}
                    beforeUpload={() => false}
                    accept=".json,.geojson"
                    onChange={({ fileList }) => {
                      key.current = crypto.randomUUID();
                      const next = { ...files };
                      const file = fileList[0]?.originFileObj;
                      if (file) next[layer] = file;
                      else delete next[layer];
                      setFiles(next);
                      setIssues(issues.filter((p) => p.layer !== layer));
                    }}
                  >
                    <Button
                      block
                      disabled={!task.editable.includes(layer) || busy}
                      icon={files[layer] ? <CheckOutlined /> : <UploadOutlined />}
                    >
                      {label(layer)}
                    </Button>
                  </Upload>
                  {issues
                    .filter((p) => p.layer === layer)
                    .map((p, i) => (
                      <Typography.Text type="danger" key={i}>
                        {p.path.join('.')} {p.message}
                      </Typography.Text>
                    ))}
                </Flex>
              ))}
            </div>
            <Flex wrap align="center" justify="space-between" gap={8}>
              <Typography.Text type="secondary">
                {job ? date(job.created) + ' · ' + status(job) : 'Ожидает решения'}
              </Typography.Text>
              <Popconfirm
                title="Заменить текущее решение?"
                description="Предыдущий отчёт будет удалён."
                disabled={!job || active}
                onConfirm={submit}
                okText="Заменить"
              >
                <Button type="primary" disabled={active} loading={busy} onClick={job ? undefined : submit}>
                  {job ? 'Заменить решение' : 'Отправить решение'}
                </Button>
              </Popconfirm>
            </Flex>
            {error && <Alert type="error" message={error} />}
            {job?.error && <Alert type="error" message={job.error} />}
          </Flex>
        </Card>
      </Flex>
      <Tabs
        items={[
          {
            key: 'checks',
            label: 'Ограничения',
            children: report ? (
              <Flex vertical gap={12}>
                {' '}
                <Table<Check>
                  size="small"
                  rowKey={(_, i) => String(i)}
                  dataSource={[...report.checks, ...report.existing_checks]}
                  onRow={(c) => ({
                    onClick: () => {
                      setAfter(true);
                      setHidden([]);
                      setFocus(c.objects);
                      if (window.innerWidth <= 900) document.querySelector('.task-map')?.scrollIntoView();
                    },
                  })}
                  columns={[
                    {
                      title: 'Проверка',
                      render: (_, c) => (
                        <>
                          {c.code} · {c.message}
                        </>
                      ),
                    },
                    {
                      title: 'Статус',
                      filters: ['failed', 'passed', 'not_checked', 'not_applicable'].map((value) => ({
                        value,
                        text: value === 'failed' ? 'Не пройдено' : label(value),
                      })),
                      onFilter: (v, c) => c.status === v,
                      render: (_, c) =>
                        c.status === 'failed' ? (
                          <Tag color={c.severity === 'warning' ? 'orange' : 'red'}>
                            {c.severity === 'warning' ? 'Предупреждение' : 'Нарушение'}
                          </Tag>
                        ) : (
                          label(c.status)
                        ),
                    },
                    { title: 'Значение', render: (_, c) => show(c.actual) + ' ' + (c.unit ?? '') },
                    { title: 'Порог', render: (_, c) => show(c.threshold) },
                    { title: 'Объекты', render: (_, c) => c.objects.join(', ') },
                  ]}
                />
              </Flex>
            ) : (
              empty
            ),
          },
          {
            key: 'attributes',
            label: 'Атрибуты',
            children: report ? (
              <Flex vertical gap={12}>
                <Typography.Title level={4}>Восстановленные атрибуты</Typography.Title>
                <Table
                  size="small"
                  rowKey={(_, i) => String(i)}
                  dataSource={report.restored}
                  columns={[
                    { title: 'Объекты', dataIndex: 'objects' },
                    { title: 'Поле', dataIndex: 'field' },
                    { title: 'Значение', dataIndex: 'value', render: show },
                    { title: 'Источник', dataIndex: 'source' },
                  ]}
                />
              </Flex>
            ) : (
              empty
            ),
          },
          {
            key: 'metrics',
            label: 'Показатели',
            children: report ? (
              <Flex vertical gap={12}>
                {' '}
                {report.assessment_reason && <Alert type="warning" message={report.assessment_reason} />}
                {report.criteria && (
                  <>
                    <Typography.Title level={4}>Критерии</Typography.Title>
                    <Table
                      size="small"
                      rowKey="id"
                      pagination={false}
                      dataSource={[
                        { id: 'efficiency', name: 'Эффективность', value: report.efficiency },
                        ...report.criteria,
                      ]}
                      columns={[
                        { title: 'Название', dataIndex: 'name' },
                        { title: 'Значение', dataIndex: 'value', render: show },
                      ]}
                    />
                  </>
                )}
                {indicators && (
                  <>
                    <Flex align="center" justify="space-between" wrap>
                      <Typography.Title level={4}>Показатели участка</Typography.Title>
                      {active && <Typography.Text>Обработано: {ready} из {indicators.length}</Typography.Text>}
                    </Flex>
                    <Table
                      size="small"
                      rowKey="id"
                      dataSource={active ? [...indicators].sort((a,b) =>
                        (a.pending?.length ?? 0) - (b.pending?.length ?? 0)) : indicators}
                      columns={[
                        { title: 'Показатель', dataIndex: 'name' },
                        { title: 'Ед.', dataIndex: 'unit' },
                        { title: 'Было', dataIndex: 'baseline', render: (v,r) =>
                          active && r.pending?.includes('baseline') ? pending : show(v) },
                        { title: 'Стало', dataIndex: 'scenario', render: (v,r) =>
                          active && r.pending?.includes('scenario') ? pending : show(v) },
                        { title: 'Изменение', dataIndex: 'delta', render: show },
                      ]}
                    />
                  </>
                )}
                {!report.indicators && !report.criteria && !report.assessment_reason && (
                  <Empty description={active ? status(job) : 'Нет рассчитанных показателей'} />
                )}
              </Flex>
            ) : (
              empty
            ),
          },
        ]}
      />
    </div>
  );
}

export default function Experiments() {
  const [route, setRoute] = useState(location.hash.slice(1));
  const [eid, tid] = route.split('/');
  const [tasks, setTasks] = useState<Task[]>([]);
  const [items, setItems] = useState<Experiment[]>([]);
  const [editor, setEditor] = useState<Partial<Experiment>>();
  const [error, setError] = useState('');
  const refresh = () =>
    request<Experiment[]>('/api/experiments')
      .then(setItems)
      .catch((e) => setError(String(e)));
  useEffect(() => {
    const change = () => setRoute(location.hash.slice(1));
    window.addEventListener('hashchange', change);
    request<Task[]>('/api/tasks')
      .then(setTasks)
      .catch((e) => setError(String(e)));
    void refresh();
    const timer = setInterval(() => {
      if (!document.hidden) void refresh();
    }, 5000);
    return () => {
      window.removeEventListener('hashchange', change);
      clearInterval(timer);
    };
  }, []);
  const item = items.find((i) => i.id === eid);
  const task = tasks.find((t) => t.id === tid);
  if (eid === 'city') return <App />;
  const trial = item && task && item.task_ids.includes(task.id);
  return (
    <Layout className="app-layout">
      <AppHeader />
      <Layout.Content
        className={trial ? 'experiment-content task-page' : 'experiment-content'}
        key={eid + '/' + tid}
      >
        <div className={trial ? 'task-shell' : 'experiment-dashboard'}>
          <Flex vertical gap={16} style={{ minWidth: 0 }}>
            <Flex justify="space-between" align="center" gap={12} wrap>
              <Breadcrumb
                items={[
                  { title: 'Эксперименты', href: item ? '#' : undefined },
                  ...(item ? [{ title: item.name, href: trial ? '#' + item.id : undefined }] : []),
                  ...(trial ? [{ title: task.name }] : []),
                ]}
              />
              {!item && (
                <Button type="primary" onClick={() => setEditor({})}>
                  Создать эксперимент
                </Button>
              )}
              {item && !trial && <Typography.Text>Обработано: {progress(item)}</Typography.Text>}
            </Flex>
            {error && <Alert type="error" message={error} />}
            {trial ? (
              <Trial key={item.id + task.id} experiment={item.id} task={task} refresh={refresh} />
            ) : item ? (
              <>
                {item.description}
                <Table<Row>
                  rowKey="task_id"
                  pagination={false}
                  size="small"
                  dataSource={item.tasks}
                  scroll={{ x: 740 }}
                  rowHoverable={false}
                  columns={[
                    ...(['city', 'territory', 'type_name'] as const).map((k, i) => ({
                      title: ['Город', 'Территория', 'Тип'][i],
                      render: (_: unknown, r: Row) => tasks.find((t) => t.id === r.task_id)?.[k] ?? r.task_id,
                    })),
                    { title: 'Состояние и этап', render: (_, r) => status(r.latest) },
                    { title: 'Нарушения', render: (_, r) => r.latest?.violations ?? '—' },
                    {
                      title: 'Действия',
                      fixed: 'right',
                      width: 102,
                      render: (_, r) => (
                        <Button size="small" href={'#' + item.id + '/' + r.task_id}>
                          Перейти
                        </Button>
                      ),
                    },
                  ]}
                />
              </>
            ) : (
              <>
                <Table<Experiment>
                  scroll={{ x: 620 }}
                  size="small"
                  rowKey="id"
                  dataSource={items}
                  columns={[
                    {
                      title: 'Название',
                      render: (_, e) => <Typography.Link href={'#' + e.id}>{e.name}</Typography.Link>,
                    },
                    { title: 'Создан', dataIndex: 'created', render: date },
                    { title: 'Обработано задач', render: (_, e) => progress(e) },
                    { title: 'Активные расчёты', dataIndex: 'active' },
                    {
                      title: 'Действия',
                      render: (_, e) => (
                        <Space>
                          <Button size="small" onClick={() => setEditor(e)}>
                            Изменить
                          </Button>
                          <Popconfirm
                            title="Удалить эксперимент?"
                            description="Все решения и отчёты будут удалены безвозвратно."
                            okText="Удалить"
                            okButtonProps={{ danger: true }}
                            onConfirm={() =>
                              request('/api/experiments/' + e.id, 'DELETE')
                                .then(refresh)
                                .catch((err) => setError(String(err)))
                            }
                          >
                            <Button size="small" danger disabled={!!e.active}>
                              Удалить
                            </Button>
                          </Popconfirm>
                        </Space>
                      ),
                    },
                  ]}
                />
              </>
            )}
            {editor && (
              <Editor
                tasks={tasks}
                item={editor}
                close={(saved) => {
                  setEditor(undefined);
                  if (saved) {
                    void refresh();
                    location.hash = saved.id;
                  }
                }}
              />
            )}
          </Flex>
          {!trial && (
            <Card title={item ? 'Метрики эксперимента' : 'Сравнение экспериментов'}>
              <Empty description="Здесь появятся графики метрик" />
            </Card>
          )}
        </div>
      </Layout.Content>
    </Layout>
  );
}
