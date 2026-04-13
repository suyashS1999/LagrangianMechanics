
class Solution():
	def __init__(self, mesh, sem, case_defObj) -> None:
		self.mesh = mesh;
		self.sem = sem;
		self.case_defObj = case_defObj;
		self.zeroForms = {};
		self.oneForms = {};
		self.twoForms = {};
		self.zeroForms_r = {};
		self.oneForms_r = {};
		self.twoForms_r = {};
		self.traces = {};
		self.t = [0];
		self.conserved_qunatities = {};
		self.aux_quantities = {};
		self.errors = {};