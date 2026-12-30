---
titolo_ricerca: "Loop Transformer: gli stessi strati, percorsi più volte"
descrizione: "Come funziona un Transformer che ripete gli stessi strati: più
  calcolo con gli stessi parametri, dove conviene, come si addestra e quanto
  richiede in generazione."
---
# Loop Transformer: gli stessi strati, percorsi più volte

Un Transformer con un solo strato viene addestrato a sommare numeri di tre
cifre. Quando gli addendi sono trentadue non trova quasi mai il totale: le
risposte giuste sono così poche che la percentuale, arrotondata a un decimale, è
0,0%. Un secondo modello ha anch'esso un solo strato, ma lo applica dodici volte
di seguito, ogni volta al risultato della volta precedente, e risponde giusto
nel 99,6% dei casi {cite}`saunshi2025reasoning`. I due modelli hanno lo stesso
numero di parametri, e il secondo li usa dodici volte.

Nel Transformer della {doc}`sezione sull'architettura <architettura>` gli strati
stanno uno sopra l'altro, e ciascuno ha i propri pesi. Per far compiere al
modello un passaggio in più si aggiunge uno strato, e con lo strato arrivano i
suoi parametri: la profondità e la dimensione crescono insieme. Il **Loop
Transformer** le separa. Ha un blocco di strati, da uno solo a qualche decina, e
lo percorre più volte (*loop*, in inglese, è il ciclo): l'uscita del blocco
diventa il suo nuovo ingresso, e i pesi restano sempre gli stessi. Ogni volta
che il blocco viene percorso si compie un’**iterazione**, e ciò che passa da
un'iterazione alla successiva è lo **stato**, una riga di numeri per ogni token.

Ripetere il blocco aumenta il calcolo e lascia invariati i parametri, al
contrario di quanto accade nella {doc}`miscela di esperti <mixture-of-experts>`,
dove crescono i parametri e il calcolo per ogni token quasi non cambia. Ci
chiediamo quindi che cosa sa fare un modello che ripete sempre la stessa
operazione, che cosa gli manca rispetto a un modello più grande, e che cosa
richiede ogni ripetizione, in addestramento e in generazione.

L'idea risale all'Universal Transformer del 2018 {cite}`dehghani2019universal`,
che la {doc}`sezione sulle tendenze <tendenzefuture>` racconta da un altro lato,
quello del numero di passaggi scelto in base alla difficoltà. Oggi le varianti
sono molte {cite}`le2026looped`, e si chiamano anche *looped Transformer* o
modelli a **profondità ricorrente**.

## Un blocco solo, ripetuto

Un modello di questo tipo si indica con due numeri separati dal segno $\otimes$,
che in questo caso non è un prodotto: prima gli strati del blocco, poi le
iterazioni. Il modello $(1 \otimes 12)$ ha un solo strato e lo applica dodici
volte; il modello $(12 \otimes 1)$ è il Transformer di sempre, con dodici strati
diversi percorsi una volta ciascuno. I confronti utili sono allora due. *A
parità di parametri*, $(1 \otimes 12)$ si confronta con $(1 \otimes 1)$, e la
differenza dice che cosa si ottiene dalle ripetizioni. *A parità di calcolo* si
confronta con $(12 \otimes 1)$, che ha dodici volte i suoi parametri, e la
differenza dice che cosa si perde a usare sempre gli stessi.

La {numref}`fig-loop-transformer` mostra i tre modelli sulle somme di trentadue
numeri. Ciascuno è stato addestrato a parte, già con il suo numero di
iterazioni, su somme di 2, 4, 8, 16 e 32 addendi, e se ne riporta il migliore di
tre addestramenti con semi diversi.

```{figure} ../figures/loop-transformer.svg
:name: fig-loop-transformer
:alt: "Tre modelli affiancati. Il primo ha un solo strato, percorso una volta: un'unità di parametri, un'unità di calcolo, 0,0% di somme giuste. Il secondo ha anch'esso un solo strato, con una freccia che dall'uscita torna all'ingresso, percorso dodici volte: un'unità di parametri, dodici di calcolo, 99,6%. Il terzo ha dodici strati diversi impilati, percorsi una volta: dodici unità di parametri, dodici di calcolo, 100,0%."
:width: 100%

Parametri, calcolo e somme giuste di tre modelli. Il primo e il secondo hanno lo
stesso numero di parametri, il secondo e il terzo eseguono lo stesso numero di
operazioni. Su questo compito conta quasi soltanto quanti strati si
attraversano, diversi o ripetuti.
```

`````{tab} Elementare

Otto amici cercano il pallone per la partita. Ognuno ha sul telefono un appunto
di una riga. Quello di Anna dice dov'è il pallone: «nell'armadio». Gli altri
sanno soltanto a chi chiedere: Bruno ha scritto «chiedi ad Anna», Carla «chiedi
a Bruno», Dario «chiedi a Carla», e poi Elena, Fabio, Gaia, fino a Hamid, che ha
scritto «chiedi a Gaia». È Hamid che deve andare a prendere il pallone.

La regola è una sola, uguale per tutti, scritta su un foglio: manda un messaggio
alla persona nominata nel tuo appunto, fatti dire che cosa c'è nel suo, e
scrivilo al posto del tuo; se il tuo appunto dice già dov'è il pallone, lascialo
com'è. Scrivono tutti nello stesso momento, e ognuno risponde con l'appunto che
ha in quel momento.

Dopo il primo giro di messaggi Bruno sa dov'è il pallone, perché ha copiato
l'appunto di Anna. Carla ha copiato quello che aveva Bruno, e adesso ha scritto
«chiedi ad Anna»: ha saltato un passaggio. Lo stesso hanno fatto tutti gli
altri, e Hamid adesso deve chiedere a Fabio. Al secondo giro il salto raddoppia,
perché anche la persona a cui si chiede ha ormai un appunto che rimanda due
posti più indietro. A questo punto in quattro sanno dov'è il pallone, e chi non
lo sa ancora ha nell'appunto il nome di una persona quattro posti più indietro.
Al terzo giro lo sanno tutti e otto.

Il foglio con la regola corrisponde al blocco di strati, e quello che c'è
scritto sono i suoi *parametri*, cioè i numeri che il modello impara. Gli
appunti, tutti insieme, sono lo *stato*, cioè quello che il modello ha capito
fino a quel momento, e ogni giro di messaggi è un’*iterazione*. [In tre giri gli
appunti sono cambiati, il foglio no]{.pt-matita}. Un Transformer normale
consegnerebbe a ogni giro un foglio diverso, quindi tre fogli da scrivere e da
conservare, e in questo caso su tutti e tre ci sarebbe la stessa regola. E se
gli amici fossero sedici, basterebbe un quarto giro con lo stesso foglio.

La stessa scena si può scrivere con le iniziali dei nomi, e un 7 al posto
dell'armadio: l'appunto di Anna diventa $a = 7$, quello di Bruno $b = a$, quello
di Carla $c = b$, fino a Hamid, $h = g$. Anche queste righe vanno lette come
appunti, e non come istruzioni già eseguite: chi legge $b = a$ sa soltanto a chi
chiedere.

`````

`````{tab} Superiore

Sia $\mathbf{S}_0 = f_{\text{pre}}(x)$ lo stato iniziale della sequenza di token
$x$, con una riga per token: nel caso più semplice sono gli embedding, nei
modelli linguistici può essere l'uscita di alcuni strati non ripetuti, il
**preludio**. Il blocco che si ripete, il **nucleo** $f_{\text{nuc}}$, è una
pila di $n_{\text{blocco}}$ strati di Transformer, con la loro attenzione e la
loro rete feed-forward. Lo si applica $I$ volte:

$$
\mathbf{S}_i = f_{\text{nuc}}(\mathbf{S}_{i-1}), \quad i = 1, \dots, I,
\qquad
\mathbf{P} = f_{\text{cod}}(\mathbf{S}_I),
$$

dove $f_{\text{cod}}$ comprende gli eventuali strati finali non ripetuti, la
**coda**, e la proiezione sul vocabolario, e $\mathbf{P}$ contiene le
distribuzioni sul token successivo. Il modello si scrive
$(n_{\text{blocco}} \otimes I)$ {cite}`saunshi2025reasoning`.

I parametri crescono con $n_{\text{blocco}}$, le operazioni con il prodotto
$n_{\text{blocco}}\, I$, che si chiama **profondità effettiva**: ogni iterazione
richiede circa due operazioni per parametro e per token, più il termine
dell'attenzione che cresce con il contesto. A parità di calcolo,
$(n_{\text{blocco}} \otimes I)$ è un caso particolare di
$(n_{\text{blocco}}\, I \otimes 1)$, quello in cui i pesi degli $I$ blocchi sono
vincolati a essere uguali: [tutto ciò che sa rappresentare lo rappresenta anche
il modello senza vincolo]{.pt-matita}. Il vincolo non toglie niente quando i
passaggi da compiere sono sempre la stessa operazione.

Consideriamo la catena di assegnazioni $a = 7$, $b = a$, $c = b$, e così via, e
chiediamo il valore dell'ultima variabile. Ogni token rappresenta
un'assegnazione: contiene il nome della variabile e il lato destro, cioè quello
che segue il segno di uguale, tutti e due in codifica one-hot. Per seguire un
rimando basta un solo strato di attenzione. I nomi fanno da chiavi $\mathbf{K}$,
i lati destri da valori $\mathbf{V}$, le query sono
$\mathbf{Q} = 2\mathbf{V} + \mathbf{K}$, e i punteggi si moltiplicano per una
costante grande, così che la softmax scelga una voce sola. Lo strato sostituisce
il lato destro di ogni variabile con quello della variabile a cui rimanda. Una
variabile che a destra ha già un numero, grazie al termine $\mathbf{K}$, legge
sé stessa e lo conserva. In uno strato completo la connessione residua
sommerebbe il lato nuovo a quello vecchio: per sostituirlo basta una seconda
testa, con i nomi sia come query sia come chiavi, che legga il lato vecchio e lo
sottragga.

Se $\mathrm{rif}_i(v)$ è il lato destro di $v$ dopo $i$ iterazioni, con la
convenzione che un valore rimanda a sé stesso, $\mathrm{rif}_i(7) = 7$, si ha

$$
\mathrm{rif}_i = \mathrm{rif}_{i-1} \circ \mathrm{rif}_{i-1},
$$

quindi ogni iterazione raddoppia la lunghezza dei salti, e una catena di $m$
assegnazioni si risolve in $\lceil \log_2 m \rceil$ iterazioni, con gli stessi
pesi per qualunque $m$, finché la codifica distingue i nomi. È una tecnica nota
nel calcolo parallelo, il *pointer jumping*.

Lo stesso raddoppio serve anche a comporre una sequenza di operazioni. Per
sapere com'è orientato un cubo dopo $n$ rotazioni eseguite in fila, a ogni
iterazione le rotazioni vicine si sostituiscono a due a due, tutte insieme, con
la rotazione equivalente. Il loro numero ogni volta si dimezza, e dopo
$\lceil \log_2 n \rceil$ iterazioni ne resta una sola. Un blocco di un solo
strato può farlo per le rotazioni del cubo e per ogni altro *gruppo finito*,
cioè un insieme finito di operazioni che si possono comporre e annullare senza
uscirne {cite}`saunshi2025reasoning`.

`````

## Che cosa aggiunge ogni iterazione

Il programma costruisce lo strato di attenzione che risolve una catena di
assegnazioni e lo applica più volte allo stato. La catena ha otto variabili,
$a = 7$, $b = a$, e così via fino a $h = g$, e la domanda è quanto vale $h$. I
pesi non vengono addestrati, sono scelti a mano.

```python
import numpy as np

NOMI = "abcdefgh"                  # otto variabili: a = 7, b = a, c = b, ...
VOCI = list(NOMI) + ["7"]          # che cosa può stare a destra dell'uguale

nomi = np.eye(8, len(VOCI))        # il nome di ciascun token
destra = np.eye(len(VOCI))[[8, 0, 1, 2, 3, 4, 5, 6]]   # il suo lato destro


def strato(destra):
    """Un'attenzione a pesi fissi, senza connessione residua:
    copia il lato destro della voce nominata."""
    query = 2 * destra + nomi      # cerca il nome che ha a destra, o sé stesso
    punteggi = 50 * query @ nomi.T           # le chiavi sono i nomi
    pesi = np.exp(punteggi - punteggi.max(axis=1, keepdims=True))
    pesi /= pesi.sum(axis=1, keepdims=True)
    return pesi @ destra                     # i valori sono i lati destri


stati = [destra]
for i in range(4):
    lati = [VOCI[j] for j in stati[i].argmax(axis=1)]
    riga = "  ".join(f"{nome}={lato}" for nome, lato in zip(NOMI, lati))
    print(f"iterazioni {i}: {riga}   risolte: {lati.count('7')}")
    stati.append(strato(stati[i]))
```

```text
iterazioni 0: a=7  b=a  c=b  d=c  e=d  f=e  g=f  h=g   risolte: 1
iterazioni 1: a=7  b=7  c=a  d=b  e=c  f=d  g=e  h=f   risolte: 2
iterazioni 2: a=7  b=7  c=7  d=7  e=a  f=b  g=c  h=d   risolte: 4
iterazioni 3: a=7  b=7  c=7  d=7  e=7  f=7  g=7  h=7   risolte: 8
```

La prima iterazione risolve soltanto $b$, e le variabili risolte sono 2; dopo la
seconda sono 4, dopo la terza 8, perché [l'uscita di un'iterazione è un'altra
lista di assegnazioni, con i rimandi più lunghi]{.pt-matita}: applicata a quella
lista, la stessa operazione fa salti lunghi il doppio. Una rete di tre strati
diversi darebbe lo stesso risultato, ma in ognuno dei tre dovrebbe esserci
questa stessa attenzione. La {numref}`fig-rimandi-raddoppiano` mostra da dove
ogni variabile legge il suo nuovo valore.

```{figure} ../figures/rimandi-che-raddoppiano.svg
:name: fig-rimandi-raddoppiano
:alt: "Quattro righe di otto caselle, una casella per ogni variabile da a ad h, con dentro il suo lato destro. In partenza 7, a, b, c, d, e, f, g: 1 variabile risolta. Fra una riga e la successiva si applica sempre lo stesso strato. Alla prima iterazione ogni variabile legge dalla casella accanto e le risolte diventano 2; alla seconda legge due posti più indietro e diventano 4; alla terza quattro posti più indietro, e tutte e 8 valgono 7."
:width: 90%

La catena di otto assegnazioni dopo zero, una, due e tre iterazioni dello
stesso strato. Ogni variabile non ancora risolta legge il lato destro di quella
a cui rimanda, e la distanza da cui legge raddoppia: 1, 2, 4.
```

Nessun addestramento ha trovato i pesi di questo esempio, e un modello
addestrato non è obbligato a scoprire lo stesso algoritmo. Il vantaggio, però,
si ritrova anche nei modelli addestrati su compiti di questo tipo. In uno
bisogna seguire trentadue rimandi dentro una sequenza di 256 lettere, e la
risposta è una fra quattro: chi tira a caso indovina circa una volta su quattro.
Un modello con un solo strato percorso una volta risponde giusto nel 49,0% dei
casi, uno addestrato a percorrere sei volte il suo unico strato nel 99,5%,
quanto una rete di sei strati diversi (99,6%) {cite}`saunshi2025reasoning`. Si
può anche far crescere il numero di iterazioni con la lunghezza dell'ingresso
già durante l'addestramento. In questo caso i modelli danno spesso la risposta
giusta anche su ingressi più lunghi di quelli visti, eseguendo più iterazioni di
quante ne abbiano provate. Bisogna però sapere, per ogni esempio di
addestramento, quante iterazioni richiede {cite}`fan2025looped`.

## Che cosa resta nei parametri

La catena di assegnazioni contiene già la risposta, che va soltanto raggiunta.
Un modello linguistico deve anche ricordare cose che nel testo non ci sono, e lì
la ripetizione aiuta meno. Lo mostra un confronto fra tre modelli addestrati
sullo stesso testo, 250 miliardi di token {cite}`saunshi2025reasoning`. Il
secondo ha tanti strati quanti il primo ed è stato addestrato percorrendoli due
volte; il terzo ha il doppio dei loro strati e dei loro parametri.

| modello | perplessità | fatti a memoria | domande su un testo | problemi di matematica | assegnazioni |
|---|---:|---:|---:|---:|---:|
| $(12 \otimes 1)$ | 8,16 | 8,2 | 26,9 | 26,7 | 35,7 |
| $(12 \otimes 2)$ | 7,90 | 9,3 | 30,8 | 34,3 | 51,2 |
| $(24 \otimes 1)$ | 7,40 | 11,2 | 33,9 | 29,3 | 47,5 |

La {doc}`perplessità <llm>` misura quanto il modello resta incerto sul token
successivo, e più è bassa meglio è; le altre colonne sono percentuali di
risposte giuste, e più sono alte meglio è. I fatti a memoria sono domande a cui
rispondere senza consultare un testo, come «qual è la capitale della Mongolia?».
Le assegnazioni chiedono il valore di una variabile dopo un breve elenco come
$a = 1$, $b = 2$, $c = a$.

Nella perplessità e nei fatti a memoria il modello che ripete recupera circa un
terzo della distanza da quello con il doppio dei parametri, nelle domande su un
testo poco più della metà. Nei problemi di matematica e nelle assegnazioni lo
supera.

Conta anche quali strati si ripetono. Un quarto modello ha gli stessi parametri
e lo stesso calcolo del secondo, ma ripete soltanto i quattro strati centrali,
che percorre quattro volte. Nei fatti a memoria arriva a 11,0, quasi quanto il
modello con il doppio dei parametri; nei problemi di matematica si ferma a 28,3,
un punto sotto. In tutte le varianti con lo stesso calcolo del modello più
grande, comunque, chi ripete lo supera nelle assegnazioni e non lo raggiunge nei
fatti a memoria. [Le ripetizioni aiutano soprattutto a elaborare quello che c'è;
per conservare quello che si è imparato contano di più i parametri]{.pt-matita}.

Il vantaggio nelle assegnazioni, però, viene quasi tutto dalle domande dirette,
quelle su $a$ o su $b$. Quando il valore passa per un'altra variabile, come per
$c$, tutti e tre i modelli restano sotto il 25%. Lo strato costruito a mano
dimostra che con le ripetizioni si può seguire una catena, ma non per questo un
modello linguistico impara a farlo.

`````{tab} Elementare

Il foglio con la regola è corto, e qui si vede il suo limite. Se nessuno degli
otto appunti dice dov'è il pallone, gli amici possono scriversi per cento giri
senza trovarlo: i messaggi spostano quello che negli appunti c'è già.

Le domande sono dunque di due tipi. In alcune, come quella del pallone, la
risposta è negli appunti e va raggiunta. In altre, come «qual è la capitale
della Mongolia?», negli appunti non c'è niente, e la risposta può venire solo
dal foglio, se qualcuno ce l'ha scritta. Nelle domande del primo tipo un gruppo
che ha un foglio solo, e lo legge due volte, si avvicina ai risultati di un
gruppo con due fogli diversi, e in certi compiti li supera. In quelle del
secondo tipo resta più lontano, perché in due fogli entra il doppio delle
notizie. Quante notizie entrano in un foglio dipende da quanto è grande, e non
cambia se lo si rilegge cento volte.

Nella scena del pallone ogni giro raddoppiava la strada, perché la regola era
scritta apposta per quella domanda. In un modello addestrato il guadagno
rallenta, anche dove rileggere serve. Passare da un giro a due aiuta molto; per
un altro miglioramento della stessa misura i giri devono diventare quattro, poi
otto. E oltre un certo punto i giri in più non servono, o peggiorano la
risposta.

Resta una questione di spazio. Tranne che in certi compiti, chi ha tempo per
dodici giri e posto per dodici fogli fa meglio a scriverne dodici diversi, uno
per giro, perché potrà metterci più regole e più notizie. Se vuole risparmiare
spazio, può scriverne otto o nove e usarne alcuni due volte, così i giri restano
dodici: ci perde pochissimo. Quando invece lo spazio non può crescere, per
esempio perché il modello deve stare dentro un telefono, rileggere può
convenire. Dipende da quanto può durare l'addestramento: se è breve è meglio una
lettura sola, se è più lungo ne convengono due, poi quattro.

`````

`````{tab} Superiore

Nei modelli addestrati a ripetere un blocco di quattro strati, fino a dodici
volte, l'accuratezza di ogni gruppo di compiti segue una legge logaritmica nella
profondità effettiva,

$$
\text{accuratezza} \approx c_0 + c_1 \log(n_{\text{blocco}}\, I),
$$

con incrementi quindi uguali a ogni raddoppio di $I$. La stessa legge vale, con
altri coefficienti, per i modelli che aggiungono strati nuovi. Il rapporto fra
la pendenza $c_1$ dei modelli che ripetono e quella degli altri misura
l'efficacia della ripetizione: se è maggiore di uno, raddoppiare le iterazioni
migliora l'accuratezza più che raddoppiare gli strati. Vale circa 1,2 nelle
assegnazioni, 0,6 nelle domande su un testo e nei problemi di matematica, 0,5
nei fatti a memoria {cite}`saunshi2025reasoning`. Nei problemi di matematica,
quindi, il vantaggio di $(12 \otimes 2)$ non si ripete con un blocco di quattro
strati.

Su biografie inventate, che un modello può conoscere solo memorizzandole, la
quantità di fatti memorizzati dipende dai parametri e non dalle iterazioni: reti
con e senza ripetizione conservano entrambe circa 2 bit per parametro
{cite}`zhu2025ouro`.

Se ripetere convenga o no dipende da quali risorse sono fissate. A parità di
parametri ripetere migliora la qualità fino a un certo numero di iterazioni;
oltre, il guadagno si satura o si inverte, e a volte l'addestramento diventa
instabile {cite}`ekbote2026loop`. Se è fissato anche il calcolo di
addestramento, ogni iterazione in più riduce il numero di token su cui il
modello si può addestrare, e ripetere conviene soltanto quando il calcolo a
disposizione è abbastanza grande: il numero di iterazioni migliore passa da una
a due, poi a quattro, e cresce circa come la potenza 0,24 del calcolo
{cite}`xiong2026truncate`.

Se invece la dimensione del modello è libera, la loss più bassa è quella di un
modello che non ripete. In queste prove chi ripete percorre più volte solo il
blocco centrale, che contiene circa metà dei parametri. Il migliore ha due
iterazioni, e a parità di calcolo arriva molto vicino a quello che non ripete,
con circa il 30% di parametri in meno, esclusi quelli degli embedding; con l’8%
di calcolo in più lo supera {cite}`xiong2026truncate`. In questo caso la
ripetizione risparmia parametri, e non calcolo. La misura, però, è la sola loss:
nei problemi di matematica e nelle assegnazioni della tabella, a parità di
calcolo, $(12 \otimes 2)$ era in vantaggio.

`````

## Addestrare un blocco che si ripete

Ripetere un blocco vuol dire ripeterne anche i difetti. Se a ogni passaggio lo
stato cresce di poco, dopo molti passaggi è cresciuto di molto; se a ogni
passaggio si contrae, dopo molti passaggi non resta traccia dell'ingresso da cui
era partito. Il programma riduce tutto a un numero solo: lo stato si dimezza a
ogni iterazione, e nella seconda versione gli si somma di nuovo l'ingresso.
Questa aggiunta si chiama **richiamo** (*recall*, da non confondere con la
{doc}`metrica </MachineLearning/metriche>` che porta lo stesso nome).

```python
for ingresso in (1.0, 3.0):
    senza = con = ingresso
    for _ in range(20):
        senza = 0.5 * senza            # lo stato si aggiorna da solo
        con = 0.5 * con + ingresso     # l'ingresso rientra a ogni iterazione
    print(f"ingresso {ingresso}: senza richiamo {senza:.3f}, "
          f"con richiamo {con:.3f}")

print(f"crescita del 10% a iterazione, dopo 32: {1.1 ** 32:.1f} volte")
```

```text
ingresso 1.0: senza richiamo 0.000, con richiamo 2.000
ingresso 3.0: senza richiamo 0.000, con richiamo 6.000
crescita del 10% a iterazione, dopo 32: 21.1 volte
```

Senza il richiamo i due ingressi finiscono nello stesso punto, e dallo stato
finale non si può più sapere da quale dei due si era partiti. Con il richiamo il
risultato è stabile e dipende dall'ingresso. Lo stato, invece di ridursi, può
anche crescere: con un aumento di appena il 10% a ogni iterazione, dopo
trentadue iterazioni è 21 volte quello di partenza.

`````{tab} Elementare

Se nessuno scrive la regola a mano, bisogna trovarla per tentativi, e al primo
colpo non è giusta. La si prova: si fanno i giri, si guarda che cosa risponde
Hamid, e se la risposta è sbagliata si ritocca la regola. Con un foglio solo il
ritocco è delicato, perché [ogni riga è stata usata in tutti i giri, e una
modifica che aggiusta l'ultimo può rovinare il primo]{.pt-matita}. Bisogna
quindi chiedersi, giro per giro, quale ritocco avrebbe ridotto l'errore, sommare
tutti questi ritocchi e correggere la regola una volta sola.

Per farlo occorre aver conservato gli appunti di ogni giro, e con molti giri
diventano un archivio. A volte si tiene conto soltanto degli ultimi giri: gli
appunti da conservare sono meno, ma la correzione che ne esce è incompleta. Di
solito è meglio fare meno giri e tenere conto di tutti.

Anche i difetti si ripetono insieme alla regola. Se a ogni copia l'appunto viene
scritto un po’ più grande, dopo trenta copie non sta più sullo schermo. Per
questo a ogni giro lo si riporta alla misura giusta, oppure si ritocca l'appunto
vecchio invece di riscriverlo da capo, e si decide ogni volta di quanto.

C'è poi il rischio di perdere il punto di partenza. Se ogni copia è un po’ più
breve di quella di prima, dopo tanti giri tutti gli appunti dicono soltanto
«chiedi»: quello di Bruno e quello di Hamid sono diventati uguali, e nessuno sa
più a chi rivolgersi. Il rimedio è che ognuno conservi l'appunto con cui è
partito, e lo rilegga a ogni giro.

Due accorgimenti completano il lavoro. Se in addestramento i giri cambiano di
volta in volta, la regola impara a funzionare con pochi e con molti. E non serve
partire dal foglio bianco: si possono prendere i fogli di un gruppo già esperto,
farne rileggere due volte soltanto una parte, e continuare l'addestramento da
lì.

`````

`````{tab} Superiore

Con i pesi condivisi il gradiente rispetto ai parametri $\theta$ del nucleo
[somma i contributi di tutte le iterazioni]{.pt-matita}:

$$
\nabla_\theta \mathcal{L} = \sum_{i=1}^{I}
\left(\frac{\partial f_{\text{nuc}}(\mathbf{s}_{i-1})}
{\partial \theta}\right)^{\!\top} \mathbf{g}_i,
\qquad
\mathbf{g}_I = \nabla_{\mathbf{s}_I} \mathcal{L},
\qquad
\mathbf{g}_{i-1} = \mathbf{J}_i^{\top} \mathbf{g}_i,
$$

dove $\mathbf{s}_i$ è lo stato $\mathbf{S}_i$ riscritto come vettore,
$\mathbf{J}_i$ è la matrice jacobiana di $f_{\text{nuc}}$ rispetto allo stato,
calcolata in $\mathbf{s}_{i-1}$, e la derivata rispetto a $\theta$ si intende
con lo stato in ingresso fissato. La loss si suppone calcolata sull'ultimo
stato; se legge anche gli stati intermedi, a $\mathbf{g}_{i-1}$ si aggiunge il
suo gradiente diretto rispetto a $\mathbf{s}_{i-1}$. È la *backpropagation
through time* (BPTT) delle
{doc}`reti ricorrenti </NaturalLanguageProcessing/modelli-sequenza>`, con la
profondità al posto del tempo, e ne eredita i difetti: i prodotti di jacobiane
possono annullarsi o esplodere, e le attivazioni da conservare crescono con $I$.

La versione **troncata** tiene solo gli ultimi termini della somma, con memoria
costante e un gradiente distorto. Il modello di Geiping e colleghi, per esempio,
retropropaga nelle ultime 8 iterazioni. Il numero totale di iterazioni, in media
33, si estrae a caso a ogni passo di addestramento, perché il modello funzioni
anche quando in generazione se ne fanno di più {cite}`geiping2025scaling`.
Quando il numero di iterazioni si può scegliere, però, a parità di calcolo poche
iterazioni con il gradiente completo danno una loss più bassa di molte con il
gradiente troncato {cite}`xiong2026truncate`.

Se $f_{\text{nuc}}$ è una {doc}`contrazione </ReinforcementLearning/mdp-valore>`
nello stato, le iterazioni convergono a un unico punto fisso, lo stesso per ogni
ingresso. Per questo molti modelli reintroducono l'ingresso a ogni iterazione,
$\mathbf{S}_i = f_{\text{nuc}}(\mathbf{E}, \mathbf{S}_{i-1})$ con
$\mathbf{E} = f_{\text{pre}}(x)$: con il richiamo il punto fisso diventa una
funzione di $\mathbf{E}$. Un'analisi dei punti fissi prevede che il richiamo,
insieme a una normalizzazione applicata dopo la connessione residua e non solo
dentro il ramo, favorisca punti fissi che attraggono gli stati vicini e
dipendono dall'ingresso; in piccole reti addestrate su scacchi, sudoku e somme
parziali l'accuratezza segue la previsione {cite}`labovich2026stability`.

Non è però una garanzia. Il modello linguistico di Geiping e colleghi ha
entrambi, e lo stato di molti suoi token converge, ma quello di altri gira in
un'orbita o continua a spostarsi {cite}`geiping2025scaling`. I modelli della
famiglia Ouro {cite}`zhu2025ouro` fanno a meno del richiamo, cioè leggono
l'ingresso soltanto nello stato iniziale, e dopo decine di iterazioni il loro
stato si sposta ancora {cite}`zhu2026loops`.

Un Loop Transformer si può anche ricavare da un modello già addestrato,
ripetendone gli strati centrali e continuando l'addestramento. GLM-5.4, un
modello linguistico di Z.ai, percorre due volte 28 strati del modello da cui è
partito. Per non far crescere la norma dello stato aggiunge a ogni iterazione un
cancello (*gate*), come quelli delle LSTM, che per ciascun token decide in quale
proporzione l'uscita del blocco entra nel flusso delle connessioni residue. Dopo
l'addestramento il cancello lascia passare poco nella prima iterazione, e di più
nella seconda {cite}`zai2026loop`.

`````

## Quando fermarsi

Non tutti i token richiedono lo stesso numero di iterazioni: nella catena di
assegnazioni $b$ è pronta dopo una, $h$ dopo tre. Il numero può restare fisso,
uguale per tutti, oppure essere deciso token per token da una **porta d'uscita**
(*exit gate*), un piccolo classificatore che dopo ogni iterazione legge lo stato
e produce la probabilità di fermarsi lì. Questa probabilità vale per un token
arrivato fino a quell'iterazione: per ricavare quella di uscire proprio in quel
punto bisogna moltiplicarla per la probabilità di esserci arrivati.

Il programma calcola le probabilità di uscita di un token che può compiere al
massimo quattro iterazioni, e quante ne compie in media. Poi trova dopo quante
ci si ferma, se si esce appena la somma delle probabilità raggiunge una soglia.

```python
porta = [0.1, 0.5, 0.8]            # probabilità di fermarsi dopo le prime tre

resta, uscita = 1.0, []
for p in porta:
    uscita.append(resta * p)       # arrivare fin qui, e fermarsi
    resta *= 1 - p
uscita.append(resta)               # la quarta, l'ultima, prende ciò che resta

media = sum(i * p for i, p in enumerate(uscita, 1))
print("probabilità di uscita:", [round(p, 2) for p in uscita])
print("iterazioni in media:  ", round(media, 2))
for soglia in (0.5, 0.9):
    somma, i = 0.0, 0
    while somma < soglia:
        somma += uscita[i]
        i += 1
    print(f"soglia {soglia}: ci si ferma dopo {i} iterazioni")
```

```text
probabilità di uscita: [0.1, 0.45, 0.36, 0.09]
iterazioni in media:   2.44
soglia 0.5: ci si ferma dopo 2 iterazioni
soglia 0.9: ci si ferma dopo 3 iterazioni
```

`````{tab} Elementare

A Bruno basta un giro di messaggi, a Hamid ne servono tre. Se si fanno sempre
tre giri, per Bruno due sono sprecati. Si può allora aggiungere un osservatore,
lo stesso per tutti, che dopo ogni giro legge l'appunto di ciascuno e dice con
quale probabilità fermarsi lì. Quando legge «nell'armadio» dice l'ottanta per
cento, e con Bruno succede già al primo giro. Con Hamid dice il dieci per cento
dopo il primo giro, il cinquanta dopo il secondo, e l'ottanta solo dopo il
terzo. Al quarto giro, se ci si arriva, ci si ferma comunque.

Su cento casi come quello di Hamid, dieci si fermano dopo il primo giro. Dei
novanta rimasti la metà si ferma dopo il secondo, e sono quarantacinque. Degli
altri quarantacinque l'ottanta per cento si ferma dopo il terzo, cioè trentasei;
gli ultimi nove fanno anche il quarto. Si potrebbe allora tirare a sorte quando
fermare Hamid, ma il risultato cambierebbe ogni volta. Si contano invece, giro
dopo giro, i casi già fermi (dieci, cinquantacinque, novantuno, cento), e ci si
ferma appena il conto raggiunge una soglia decisa prima. Con la soglia a
cinquanta Hamid fa due giri, e ha ancora in mano il nome di Dario; con la soglia
a novanta ne fa tre, e sa dov'è il pallone. Una soglia più alta chiede più
lavoro e lascia meno rischi.

Anche l'osservatore va addestrato, e lasciato a sé stesso impara una cosa
inutile. In addestramento un giro in più quasi sempre aiuta un poco, quindi
all'osservatore conviene dire ogni volta «ancora uno», e si finisce per fare
sempre tutti i giri. Per evitarlo lo si premia anche quando tiene aperte più
possibilità, invece di puntare tutto sull'ultimo giro.

C'è poi un limite: [una regola addestrata con quattro giri può funzionare
peggio, se i giri diventano otto]{.pt-matita}. Nei modelli in cui lo si è
misurato le risposte peggiorano di poco nelle domande a scelta multipla, di più,
e a volte di molto, nei problemi difficili di matematica. La regola degli otto
amici, scritta a mano, continua a funzionare anche con un giro in più; una
regola imparata per tentativi non lo garantisce.

`````

`````{tab} Superiore

Per un token arrivato all'iterazione $i$ la porta calcola la probabilità di
fermarsi lì, $\lambda_i = \sigma(\mathbf{w}^\top \mathbf{r}_i + b)$, dove
$\mathbf{r}_i$ è la riga di $\mathbf{S}_i$ che corrisponde al token, scritta
come vettore colonna, $\sigma$ è la sigmoide, e $\mathbf{w}$ e $b$ sono appresi.
La probabilità di uscire proprio all'iterazione $i$ è

$$
p(i) = \lambda_i \prod_{j < i} (1 - \lambda_j) \quad (i < I),
\qquad
p(I) = \prod_{j < I} (1 - \lambda_j),
$$

con l'ultima iterazione che raccoglie la massa rimasta. In addestramento la coda
$f_{\text{cod}}$ si applica dopo ogni iterazione, che ha così una sua
previsione, e si minimizza

$$
\sum_{i=1}^{I} p(i)\, \ell_i - \beta\, H(p),
$$

dove $\ell_i$ è l'entropia incrociata della previsione fatta dopo $i$
iterazioni, $H(p)$ l'entropia della distribuzione di uscita e $\beta > 0$ il suo
peso {cite}`zhu2025ouro`. Senza il secondo termine la distribuzione collassa su
$I$, perché $\ell_i$ di norma diminuisce con $i$. In generazione si esce alla
prima iterazione in cui $\sum_{j \le i} p(j)$ raggiunge una soglia $q$: la
regola è deterministica, e $q$ stabilisce il compromesso fra calcolo e
accuratezza. Sommare le probabilità di arresto fino a una soglia è il principio
dell’*Adaptive Computation Time* di Graves {cite}`graves2016adaptive`, che
l'Universal Transformer applica a ogni posizione {cite}`dehghani2019universal`.

[Se in addestramento il numero di iterazioni è fisso, aumentarlo dopo non
equivale a ragionare più a lungo]{.pt-matita}. Un modello da 1,4 miliardi di
parametri addestrato con $I = 4$ risponde giusto alle domande di MMLU nel 41,2%
dei casi dopo un'iterazione, nel 67,5% dopo quattro e nel 64,5% dopo otto. Dove
serve un lungo ragionamento la caduta è più forte: un modello della stessa
famiglia, da 2,6 miliardi di parametri e addestrato anche a scrivere i passaggi,
su OlympiadBench, il caso peggiore, scende dal 76,4% dopo quattro iterazioni al
39,3% dopo otto {cite}`zhu2025ouro`.

`````

## Tempo e memoria in generazione

Un modello linguistico scrive un token alla volta, e per ogni token deve
completare tutte le iterazioni, ciascuna dopo la precedente: il tempo cresce in
proporzione al loro numero, come se gli strati fossero davvero tanti. La memoria
dei pesi invece non cresce, ma ce n'è un'altra, quella della
{doc}`KV cache <llm>`, in cui il modello conserva le chiavi e i valori dei token
già letti. Lo stato cambia a ogni iterazione, e con lo stato cambiano le chiavi
e i valori: nella versione più semplice serve una cache per ogni iterazione.

Il programma aggiunge alla catena una nona assegnazione, $z = h$, quando le
altre otto sono già state elaborate, e confronta che cosa succede conservando
tutti gli stati, solo l'ultimo o solo il primo.

```python
def aggiungi(stato_letto, iterazioni=4):
    """Un nono token, z = h, legge gli stati conservati degli altri otto."""
    lato = VOCI.index("h")
    for t in range(iterazioni):
        if VOCI[lato] != "7":
            lato = stato_letto(t)[lato].argmax()
    return VOCI[lato]


print("uno stato per iterazione: z =", aggiungi(lambda t: stati[t]))
print("solo l'ultimo stato:      z =", aggiungi(lambda t: stati[3]))
print("solo il primo stato:      z =", aggiungi(lambda t: stati[0]))
```

```text
uno stato per iterazione: z = 7
solo l'ultimo stato:      z = 7
solo il primo stato:      z = d
```

Con tutti gli stati il token nuovo ripercorre la strada degli altri. Con il solo
ultimo trova la risposta già pronta, e gli basta un quarto della memoria. Con il
solo primo può avanzare di un rimando per volta, e dopo quattro iterazioni non
ha ancora finito.

`````{tab} Elementare

Arriva Zoe, la nona, con l'appunto «chiedi a Hamid». Gli altri hanno già finito
i loro giri e non ricominciano per lei: Zoe può soltanto consultare gli appunti
che hanno conservato.

Se ognuno ha tenuto l'appunto di partenza e una copia di quello che aveva dopo
ciascun giro, Zoe fa come se fosse stata lì dall'inizio. Legge il primo appunto
di Hamid, che la manda da Gaia; il secondo di Gaia, che la manda da Elena; il
terzo di Elena, che la manda da Anna, e Anna sa dov'è il pallone. Funziona, ma
ognuno ha dovuto conservare quattro appunti invece di uno. Se qualcuno, come
Bruno, si fosse fermato prima, avrebbe meno copie: per i giri che gli mancano si
leggerebbe la sua ultima.

Se invece hanno conservato solo l'ultimo, Zoe legge quello di Hamid, che ormai
dice «nell'armadio», e ha finito al primo giro. E se hanno conservato solo il
primo, Zoe risale la fila una persona alla volta, da Hamid a Gaia, a Fabio, a
Elena, e dopo quattro giri ha in mano il nome di Dario.

In un modello vero si è misurata la stessa differenza. Con gli appunti di tutti
i giri risolve quasi settantanove problemi di aritmetica su cento, con il solo
ultimo altrettanti, con il solo primo meno di diciannove. In un'altra prova,
invece, è andata meglio conservando solo gli appunti del secondo giro: non si
perdeva quasi niente, mentre con gli appunti dell'ultimo giro si perdevano sette
problemi su cento. [Un appunto solo, però, basta soltanto a chi arriva
dopo]{.pt-matita}: finché gli otto amici stanno facendo i loro giri l'ultimo non
esiste ancora, e ciascuno ha bisogno degli appunti del giro in corso. C'è anche
una via di mezzo, che dei giri dopo il primo conserva soltanto gli appunti delle
ultime persone arrivate.

Rimane il problema del tempo, perché un giro può cominciare solo quando è finito
il precedente. Per fare più in fretta si può cambiare la regola. Al secondo giro
Zoe non parte più dall'appunto che ha scritto lei al primo, ma da quello che al
primo giro aveva scritto Hamid, arrivato subito prima di lei; al terzo parte da
quello che Hamid aveva scritto al secondo, e così via. Gli appunti di Hamid sono
già tutti pronti, quindi Zoe può fare i suoi giri tutti insieme. A ogni giro,
però, deve rileggere anche l'appunto con cui è arrivata, e riportare i due alla
stessa misura, perché il più grande non copra l'altro: altrimenti le risposte
peggiorano.

`````

`````{tab} Superiore

All'iterazione $i$ le chiavi e i valori sono proiezioni degli stati interni a
quell'iterazione, quindi un modello $(n_{\text{blocco}} \otimes I)$ conserva per
ogni token tante coppie quante un modello con $n_{\text{blocco}}\, I$ strati
diversi: [il risparmio sui pesi non si estende alla KV cache]{.pt-matita}. Se un
token è uscito prima, le sue chiavi e i suoi valori mancano nelle iterazioni che
non ha eseguito, e i token successivi leggono gli ultimi disponibili; è
possibile perché le matrici di proiezione sono le stesse a ogni iterazione
{cite}`geiping2025scaling`.

Zhu e colleghi, su un modello con $I = 4$, confrontano le scorciatoie possibili
{cite}`zhu2025ouro`. Durante la generazione, tenere solo la cache dell'ultima
iterazione lascia quasi intatta l'accuratezza su GSM8K, problemi di aritmetica a
parole (78,85% contro 78,92%), e la riduce di due punti su MATH-500 (80,40%
contro 82,40%); tenere solo quella della prima la fa crollare (18,73% e 8,43%).
L'ultima non è sempre la scelta migliore. In un'altra prova, con due modelli
della stessa famiglia e 128 problemi di GSM8K, conservare la cache della seconda
iterazione fa perdere a ciascuno una sola risposta giusta; conservare quella
della quarta ne fa perdere otto o nove {cite}`zhu2026loops`.

Durante la lettura della richiesta (*prefill*) servono invece tutte e quattro. I
token avanzano insieme, quindi all'iterazione $i$ le chiavi e i valori
dell'ultima non esistono ancora, e sostituirli con quelli di un'iterazione
precedente fa perdere oltre dieci punti su GSM8K {cite}`zhu2025ouro`. GLM-5.4
usa una soluzione intermedia: la seconda iterazione riutilizza le chiavi e i
valori che l'attenzione sparsa ha selezionato nella prima, e ne conserva di
propri solo in una finestra scorrevole sui token recenti {cite}`zai2026loop`.

La latenza resta proporzionale a $I$, perché l'iterazione $i$ di un token
aspetta la $i-1$. L'attesa si elimina se l'iterazione $i$ parte invece dallo
stato che il token precedente aveva dopo l'iterazione $i-1$, già disponibile: le
$I$ iterazioni di uno stesso token si possono allora eseguire insieme, con lo
stesso numero di operazioni. È il *Parallel Loop Transformer*
{cite}`wu2025parallel`. A quello stato si unisce ogni volta l'embedding del
token corrente, senza il quale il modello fa peggio di uno che non ripete; e i
due termini vanno normalizzati separatamente prima di combinarli, perché le loro
norme sono diverse e il più grande può coprire l'altro {cite}`ekbote2026loop`.

`````

## Iterazioni e passaggi scritti

C'è un altro modo di dedicare più calcolo a una risposta: far scrivere al
modello i passaggi intermedi, un token dopo l'altro, prima della conclusione. È
la *catena di pensiero*, di cui si occupa la
{doc}`sezione sul post-training <post-training>`. Viene naturale pensare che
ogni iterazione sia un passaggio del ragionamento che il modello compie senza
scriverlo. Nella catena di assegnazioni costruita a mano è così, perché ogni
iterazione segue una parte dei rimandi.

Nei modelli linguistici in cui lo si è misurato, invece, in generale non è così.
Se dopo un'iterazione la parola più probabile è «Parigi», dopo la successiva di
solito è ancora «Parigi», spesso con una probabilità più alta. A seconda del
modello, fra il 42% e il 68% delle previsioni vengono confermate in questo modo;
quelle che cambiano sono molte meno, fra il 3% e il 22%. Negli altri casi la
parola resta la stessa, ma il modello non ne diventa più sicuro. E quando le
iterazioni correggono la risposta a un problema di matematica, passano per un
risultato intermedio al massimo nel 16% dei casi {cite}`zhu2026loops`.

Fanno eccezione le catene di rimandi scritte nel testo, dove le più lunghe
richiedono davvero più iterazioni: in uno di quei modelli, sulle catene di tre
passaggi, tre iterazioni invece di una portano le risposte giuste dal 32%
all’82%. Nel modello su cui lo si è provato, a parità di calcolo, far scrivere
una catena di pensiero più lunga migliora quasi sempre le risposte più che
aggiungere iterazioni {cite}`zhu2026loops`.

Le due strade si possono combinare: un modello che ripete gli strati può
arrivare alla stessa risposta con una catena più corta {cite}`zhu2026loops`.
Hanno però una differenza che conta per chi vuole controllare il modello, perché
la catena scritta si può leggere e le iterazioni no. Ne parla la sezione sulle
{doc}`catene fedeli </Ragionamento/catene-fedeli>`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un Loop Transformer percorre più volte gli stessi strati, sempre con gli
  stessi numeri: è un foglio con una regola sola, applicata agli appunti che la
  regola stessa ha appena riscritto. Così il modello fa più calcoli senza
  diventare più grande.
- Ripetere aiuta soprattutto quando la risposta è già nel testo e va raggiunta.
  Con la regola giusta ogni giro raddoppia la strada: otto amici in tre giri,
  sedici in quattro. Un modello addestrato, però, può non imparare quella
  regola.
- Ripetere aiuta meno a ricordare. I fatti stanno nel foglio, e un foglio non
  diventa più grande perché lo si rilegge. Con lo spazio per più fogli diversi
  conviene usarli, tranne che in certi compiti; la ripetizione conviene quando
  lo spazio manca e l'addestramento può durare abbastanza.
- L'addestramento è delicato, perché ogni riga della regola vale per tutti i
  giri e ogni difetto si ripete con lei. Aiuta rileggere a ogni giro l'appunto
  di partenza, per non perderlo, e riportare gli appunti alla misura giusta.
- Il numero di giri può essere deciso da un osservatore, che ferma i giri quando
  l'appunto gli sembra abbastanza definitivo. Fare più giri di quelli provati in
  addestramento può peggiorare la risposta.
- Ogni giro richiede tempo, e anche memoria, se si conservano gli appunti di
  tutti i giri. A chi arriva dopo basta di solito l'appunto di un giro solo,
  purché non sia il primo.
- In un modello linguistico un giro in più, in generale, non è un passaggio di
  ragionamento in più: il più delle volte lascia la parola già scelta. E i giri,
  a differenza dei passaggi scritti, non si possono leggere.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un Loop Transformer applica $I$ volte un nucleo di $n_{\text{blocco}}$ strati
  con gli stessi pesi, $\mathbf{S}_i = f_{\text{nuc}}(\mathbf{S}_{i-1})$. I
  parametri crescono con $n_{\text{blocco}}$, il calcolo con la profondità
  effettiva $n_{\text{blocco}}\, I$. A parità di calcolo è un caso particolare
  del Transformer senza pesi condivisi.
- Un solo strato di attenzione può risolvere una catena di $m$ assegnazioni in
  $\lceil \log_2 m \rceil$ iterazioni, perché l'aggiornamento
  $\mathrm{rif}_i = \mathrm{rif}_{i-1} \circ \mathrm{rif}_{i-1}$ raddoppia i
  salti. Un modello linguistico addestrato non impara per forza questo
  algoritmo.
- A parità di parametri la ripetizione migliora soprattutto i compiti di
  elaborazione; i fatti memorizzabili restano circa 2 bit per parametro. Se è
  fissato il calcolo di addestramento e la dimensione è libera, la loss più
  bassa è di un modello che non ripete; se è fissata anche la dimensione,
  conviene ripetere solo quando il calcolo a disposizione è abbastanza grande
  {cite}`xiong2026truncate`.
- Il gradiente somma i contributi di tutte le iterazioni, e la versione troncata
  è distorta. Una contrazione senza richiamo dell'ingresso ha un punto fisso
  uguale per tutti gli ingressi; richiamo, normalizzazione e cancelli aiutano a
  tenere lo stato stabile e dipendente dall'ingresso.
- La porta d'uscita definisce $p(i) = \lambda_i \prod_{j<i}(1 - \lambda_j)$ per
  $i < I$, con la massa rimasta all'ultima iterazione, e va addestrata con un
  termine di entropia, o la distribuzione collassa proprio sull'ultima. Oltre il
  numero di iterazioni usato in addestramento l'accuratezza può diminuire.
- In generazione la latenza cresce con $I$, e la KV cache pure, se ogni
  iterazione ha la sua. Dopo il prefill basta di solito quella di una sola
  iterazione: non la prima, e non sempre l'ultima
  {cite}`zhu2025ouro,zhu2026loops`.
- Nei modelli linguistici in cui lo si è misurato un'iterazione non corrisponde,
  in generale, a un passaggio di ragionamento: conferma il token già scelto
  molto più spesso di quanto lo cambi {cite}`zhu2026loops`. E le iterazioni, a
  differenza della catena di pensiero scritta, non si possono leggere.
```
`````

Denso o sparso, percorso una volta o più volte, il modello che esce dal
pre-addestramento ha ancora bisogno di un passo, il
{doc}`post-training <post-training>`.
