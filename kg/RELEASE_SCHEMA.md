# OptoMatKG | Released graph schema


A Study represents one archived literature record. A System represents one investigated material or device system within that record. Use `studyId` for the DOI-based record identifier and `sysId` for the system identifier, formatted as `<normalized_DOI>#sys<index>`. Keep the system suffix when joining results. Combining maxima from different systems in one paper can produce a performance profile that no individual system achieved.

### Node labels and CSV fields

| Label | Nodes | Property columns |
|---|---:|---|
| Characterization | 135,164 | charName |
| Material | 431,620 | matName,mpId,matClass |
| Measurement | 160,261 | meaName |
| Performance | 347,718 | perfName,perfValueNumeric:double,unit |
| Process | 214,990 | procName,stepOrder:int |
| Property | 810,143 | propName,propValueNumeric:double,unit |
| Structure | 238,765 | structName |
| Study | 76,079 | studyId |
| System | 210,619 | sysId,sysName |

### Directed relationships

| Type | Direction | Edges |
|---|---|---:|
| HAS_PROPERTY | Material → Property | 810,143 |
| TESTED_BY | Property → Measurement | 541,309 |
| DETERMINES | Structure → Property | 447,505 |
| CONSIST_OF | System → Material | 431,620 |
| HAS_PERFORMANCE | System → Performance | 347,718 |
| TESTED_BY | Performance → Measurement | 311,667 |
| HAS_STRUCTURE | Material → Structure | 238,765 |
| HAS_PROCESS | Study → Process | 214,990 |
| HAS_SYSTEM | Study → System | 210,619 |
| OBTAINED_WITH | Measurement → Characterization | 161,369 |
| ACT_ON | Process → System | 71,192 |
| HAS_COMPONENT | System → Material | 46,312 |

`TESTED_BY` appears twice because it has two source labels (852,976 edges in total).

The ten core types account for 3,786,897 edges. The auxiliary `HAS_COMPONENT` type adds 46,312. Every auxiliary edge connects a System and Material already connected by `CONSIST_OF`. For counts of distinct system–material associations, use `CONSIST_OF` alone or deduplicate endpoint pairs. Keep all eleven types when reproducing the total relationship count.


