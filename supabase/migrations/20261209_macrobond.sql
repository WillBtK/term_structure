-- Macrobond Web API series provider: private schema (not exposed via REST).
-- Read by the `macrobond` Edge Function over the direct DB connection.
drop schema if exists macrobond cascade;
create schema macrobond;
revoke all on schema macrobond from public, anon, authenticated;

-- Series catalogue: term premium (tp), expected short-rate average (er) and
-- fitted yield (fy) for every country/instrument/tenor, plus US liquidity.
create materialized view macrobond.catalog as
with g as (
  select country, instrument, tenor, min(date) as start_date, max(date) as end_date
  from public.term_premia group by 1, 2, 3
), m(code, label, ord) as (
  values ('tp', 'term premium', 1), ('er', 'expected short rate (avg)', 2), ('fy', 'fitted yield', 3)
)
select
  m.code || '_' || lower(g.country) || '_' || case g.instrument when 'nominal' then 'nom' else 'ilb' end
    || '_' || case when g.tenor < 1 then (g.tenor * 12)::int || 'm' else g.tenor::int || 'y' end as prim_name,
  g.country || ' ' || case g.instrument when 'nominal' then 'nominal' else 'inflation-linked (real)' end
    || ' ' || case when g.tenor < 1 then (g.tenor * 12)::int || 'm' else g.tenor::int || 'y' end
    || ' ' || m.label || ', %' as description,
  case g.country when 'UK' then 'gb' else lower(g.country) end as region,
  g.country, g.instrument, g.tenor::float8 as tenor, m.code as measure, m.ord,
  '%'::text as unit, g.start_date, g.end_date,
  null::text as bm_source, null::text as bm_metric
from g cross join m
union all
select v.prim_name, v.description, 'us', 'US', v.instrument, null, 'liq', 4, 'bp', b.s, b.e, v.src, v.met
from (values
  ('liq_us_nom', 'US Treasury liquidity: Hu-Pan-Wang noise (RMSE vs own curve fit), bp', 'nominal', 'ust_noise', 'rmse'),
  ('liq_us_nom_gsw', 'US Treasury liquidity: Hu-Pan-Wang noise (RMSE vs Fed GSW curve), bp', 'nominal', 'ust_noise', 'rmse_gsw'),
  ('liq_us_ilb', 'US TIPS liquidity: Hu-Pan-Wang-style noise (RMSE vs own curve fit), bp', 'real', 'tips_noise', 'rmse')
) v(prim_name, description, instrument, src, met)
cross join lateral (
  select min(date) s, max(date) e from public.benchmarks where source = v.src and metric = v.met and maturity = 0
) b;
create unique index on macrobond.catalog (prim_name);
create index on macrobond.catalog (country, measure);

-- Hourly refresh so new daily data and date ranges appear.
create extension if not exists pg_cron;
select cron.schedule('macrobond-catalog', '7 * * * *', 'refresh materialized view concurrently macrobond.catalog');

create or replace function macrobond.meta(c macrobond.catalog) returns jsonb
language sql immutable as $$
  select jsonb_build_object(
    'PrimName', c.prim_name, 'Description', c.description, 'Region', c.region,
    'Frequency', 'daily', 'DayMask', 62, 'DisplayUnit', c.unit,
    'Source', 'Term Premium Atlas',
    'StartDate', to_char(c.start_date, 'YYYY-MM-DD"T"00:00:00'),
    'EndDate', to_char(c.end_date, 'YYYY-MM-DD"T"00:00:00'),
    'EntityType', 'TimeSeries')
$$;

-- One series as a Macrobond DownloadResult ({data:{dates,values,metaData}} or {error}).
create or replace function macrobond.load_series(p_name text, p_meta_only boolean default false)
returns jsonb language plpgsql stable as $$
declare
  c macrobond.catalog;
  d jsonb;
begin
  select * into c from macrobond.catalog where prim_name = lower(trim(p_name));
  if not found then
    return jsonb_build_object('error', 'Series ' || p_name || ' not found');
  end if;
  if p_meta_only then
    return jsonb_build_object('data', jsonb_build_object('metaData', macrobond.meta(c)));
  end if;
  if c.measure = 'liq' then
    select jsonb_build_object(
      'dates', jsonb_agg(to_char(date, 'YYYY-MM-DD"T"00:00:00') order by date),
      'values', jsonb_agg(round((value * 10000)::numeric, 3) order by date))
    into d from public.benchmarks
    where source = c.bm_source and metric = c.bm_metric and maturity = 0 and value is not null;
  else
    select jsonb_build_object(
      'dates', jsonb_agg(to_char(date, 'YYYY-MM-DD"T"00:00:00') order by date),
      'values', jsonb_agg(round((v * 100)::numeric, 4) order by date))
    into d from (
      select date, case c.measure when 'tp' then term_premium when 'er' then expected else observed end as v
      from public.term_premia
      where country = c.country and instrument = c.instrument and tenor = c.tenor
    ) t where v is not null;
  end if;
  if d is null or d->'dates' = 'null'::jsonb then
    return jsonb_build_object('error', 'Series ' || p_name || ' has no data');
  end if;
  c.start_date := (d->'dates'->>0)::date;
  return jsonb_build_object('data', d || jsonb_build_object('metaData', macrobond.meta(c)));
end $$;

create or replace function macrobond.search(p_query text) returns jsonb
language sql stable as $$
  select coalesce(jsonb_agg(macrobond.meta(c) order by c.country, c.instrument, c.ord, c.tenor), '[]'::jsonb)
  from macrobond.catalog c
  where not exists (
    select 1 from regexp_split_to_table(lower(coalesce(p_query, '')), '\s+') w
    where w <> '' and lower(c.description || ' ' || c.prim_name || ' ' || c.region) not like '%' || w || '%')
$$;

-- Tree: one folder per country, one leaf per instrument (+ US liquidity).
create or replace function macrobond.tree() returns jsonb
language sql stable as $$
  select jsonb_agg(jsonb_build_object('Description', country, 'Children', kids) order by country = 'US' desc, country)
  from (
    select country, jsonb_agg(jsonb_build_object(
      'Description', case when measure = 'liq' then 'Liquidity'
                          when instrument = 'nominal' then 'Nominal' else 'Inflation-linked (real)' end,
      'SeriesReference', lower(country) || '_' || case when measure = 'liq' then 'liq'
                          when instrument = 'nominal' then 'nom' else 'ilb' end)
      order by measure = 'liq', instrument) as kids
    from (select distinct country, instrument, case when measure = 'liq' then 'liq' else 'x' end as measure
          from macrobond.catalog) s
    where not (measure = 'liq' and instrument = 'real')
    group by country
  ) t
$$;

-- Leaf listing: tenors as rows, measures as aspects (tabs).
create or replace function macrobond.list(p_ref text) returns jsonb
language plpgsql stable as $$
declare cc text := upper(split_part(p_ref, '_', 1)); kind text := split_part(p_ref, '_', 2);
begin
  if kind = 'liq' then
    return jsonb_build_object('groups', jsonb_build_array(jsonb_build_object('series',
      (select jsonb_agg(jsonb_build_object('description', c.description,
                'entityMeta', jsonb_build_array(macrobond.meta(c))) order by c.prim_name)
       from macrobond.catalog c where c.country = cc and c.measure = 'liq'))));
  end if;
  return jsonb_build_object(
    'aspects', '[{"name":"Term premium"},{"name":"Expected short rate"},{"name":"Fitted yield"}]'::jsonb,
    'groups', jsonb_build_array(jsonb_build_object('series', (
      select jsonb_agg(jsonb_build_object(
               'description', split_part(tp.prim_name, '_', 4),
               'entityMeta', jsonb_build_array(macrobond.meta(tp), macrobond.meta(er), macrobond.meta(fy)))
             order by tp.tenor)
      from macrobond.catalog tp
      join macrobond.catalog er on er.country = tp.country and er.instrument = tp.instrument and er.tenor = tp.tenor and er.measure = 'er'
      join macrobond.catalog fy on fy.country = tp.country and fy.instrument = tp.instrument and fy.tenor = tp.tenor and fy.measure = 'fy'
      where tp.country = cc and tp.measure = 'tp'
        and tp.instrument = case kind when 'nom' then 'nominal' else 'real' end))));
end $$;
