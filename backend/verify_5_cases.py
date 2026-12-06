from backend.cost_engine import CostPredictionEngine
from backend.insurance_engine import InsuranceClaimEngine
from backend.vehicles_catalog import get_vehicle_info

engine = CostPredictionEngine()

test_cases = [
    {
        'id': 1,
        'name': 'Tata Nexon - Minor Scratch',
        'vehicle': 'nexon',
        'component': 'front_left_door',
        'damage_type': 'scratch',
        'severity': 'Minor',
        'area': 620.0,
        'material': 'sheet_metal',
        'age': 2,
    },
    {
        'id': 2,
        'name': 'Tata Nexon - Severe Dent',
        'vehicle': 'nexon',
        'component': 'front_left_door',
        'damage_type': 'dent',
        'severity': 'Severe',
        'area': 14200.0,
        'material': 'sheet_metal',
        'age': 2,
    },
    {
        'id': 3,
        'name': 'Toyota Innova - Moderate Bumper Damage',
        'vehicle': 'innova',
        'component': 'front_bumper',
        'damage_type': 'dent',
        'severity': 'Moderate',
        'area': 5800.0,
        'material': 'plastic',
        'age': 3,
    },
    {
        'id': 4,
        'name': 'Hyundai Creta - Broken Headlight',
        'vehicle': 'creta',
        'component': 'headlight',
        'damage_type': 'lamp_broken',
        'severity': 'Severe',
        'area': 1650.0,
        'material': 'plastic',
        'age': 2,
    },
    {
        'id': 5,
        'name': 'Mahindra Thar - Severe Door Damage',
        'vehicle': 'thar',
        'component': 'front_left_door',
        'damage_type': 'dent',
        'severity': 'Severe',
        'area': 21000.0,
        'material': 'sheet_metal',
        'age': 3,
    },
]

print('=' * 80)
print('COMPREHENSIVE 5-CASE COST ESTIMATION & INSURANCE CLAIM VERIFICATION')
print('=' * 80)

for tc in test_cases:
    veh_info = get_vehicle_info(tc['vehicle'])
    cost_res = engine.predict_cost(
        vehicle_key=tc['vehicle'],
        component_id=tc['component'],
        damage_type=tc['damage_type'],
        severity=tc['severity'],
        normalized_area=tc['area'],
        vehicle_age_years=tc['age'],
    )
    c_range = cost_res['estimatedCostRange']
    p, l, pt = cost_res['expectedPartsCost'], cost_res['expectedLaborCost'], cost_res['expectedPaintCost']
    
    # Deductible: 1000 for standard, 2000 for >1500cc / large SUV
    deductible = 2000 if veh_info and (veh_info.segment_cost_tier >= 1.5 or veh_info.hourly_labor_rate >= 750) else 1000

    item_ins = InsuranceClaimEngine.estimate_claim(
        estimated_cost_range=c_range,
        parts_cost=p,
        labor_cost=l,
        paint_cost=pt,
        material_type=tc['material'],
        vehicle_age_years=tc['age'],
        is_zero_dep=False,
        compulsory_deductible=deductible,
        is_item_level=True,
        component_name=cost_res['component'],
    )

    overall_ins = InsuranceClaimEngine.estimate_claim(
        estimated_cost_range=c_range,
        parts_cost=p,
        labor_cost=l,
        paint_cost=pt,
        material_type=tc['material'],
        vehicle_age_years=tc['age'],
        is_zero_dep=False,
        compulsory_deductible=deductible,
        is_item_level=False,
    )

    print(f"\n[{tc['id']}] {tc['name']}")
    print(f"    Vehicle: {veh_info.make} {veh_info.model} (Tier: {veh_info.segment_cost_tier}x, Labor: Rs. {veh_info.hourly_labor_rate}/hr, Deductible: Rs. {deductible})")
    print(f"    Component: {cost_res['component']} ({tc['material']}) | Damage: {tc['damage_type'].title()} ({tc['severity']}) | Area: {tc['area']} px2")
    print(f"    Cost Estimation Range: Rs. {c_range[0]:,} - Rs. {c_range[1]:,} (Center: Rs. {cost_res['costCenter']:,})")
    print(f"      - Parts: Rs. {p:,} | Labor: Rs. {l:,} | Paint: Rs. {pt:,}")
    print(f"      - Cost XAI: {cost_res['costExplanation']}")
    print(f"    Insurance Claim Range: Rs. {item_ins['estimatedClaimRange'][0]:,} - Rs. {item_ins['estimatedClaimRange'][1]:,}")
    print(f"      - Claim XAI: {item_ins['claimExplanation']}")
    print(f"    Overall Settlement (less Rs. {deductible} excess):")
    print(f"      - Gross Repair Cost: Rs. {c_range[0]:,} - Rs. {c_range[1]:,}")
    print(f"      - Eligible Claim Payout: Rs. {overall_ins['estimatedClaimRange'][0]:,} - Rs. {overall_ins['estimatedClaimRange'][1]:,}")
    print(f"      - Customer Payable: Rs. {overall_ins['customerPayableRange'][0]:,} - Rs. {overall_ins['customerPayableRange'][1]:,}")
